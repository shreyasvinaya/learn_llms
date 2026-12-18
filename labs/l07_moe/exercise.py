"""Lab L07 exercise: a Mixture-of-Experts (MoE) feed-forward layer.

Pieces and the papers they come from:

- Experts are SwiGLU MLPs: Shazeer (2020), "GLU Variants Improve Transformer",
  arXiv:2002.05202.
- Sparse top-k routing: Shazeer et al. (2017), arXiv:1701.06538; Mixtral
  (Jiang et al., 2024, arXiv:2401.04088) uses top-2 of 8.
- Load-balancing auxiliary loss ``E * sum_i f_i * P_i``: Switch Transformer
  (Fedus et al., 2021, arXiv:2101.03961), generalised to top-k as in DeepSeekMoE
  (Dai et al., 2024, arXiv:2401.06066).
- Shared experts that every token uses: DeepSeekMoE (arXiv:2401.06066).
- Auxiliary-loss-free balancing with a per-expert selection bias: Wang et al. (2024),
  arXiv:2408.15664, used in DeepSeek-V3 (arXiv:2412.19437) with sigmoid scores.
"""

from __future__ import annotations

from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F  # noqa: F401  (you will need it)
from torch import Tensor, nn

ScoreFunc = Literal["softmax", "sigmoid"]


class RouterOutput(NamedTuple):
    """What the router returns for ``N`` tokens.

    Attributes
    ----------
    weights : Tensor
        Gate weights of the chosen experts, shape ``(N, k)``.
    indices : Tensor
        Chosen expert ids, shape ``(N, k)``, int64.
    probs : Tensor
        Router scores normalised to sum to 1 over experts, shape ``(N, E)``. Used by
        the auxiliary loss.
    """

    weights: Tensor
    indices: Tensor
    probs: Tensor


class MoEOutput(NamedTuple):
    """What the MoE layer returns.

    Attributes
    ----------
    y : Tensor
        Layer output, same shape as the input.
    aux_loss : Tensor
        Scalar load-balancing loss (add ``alpha * aux_loss`` to the LM loss).
    counts : Tensor
        Tokens routed to each expert, shape ``(E,)``, int64.
    """

    y: Tensor
    aux_loss: Tensor
    counts: Tensor


# ---------------------------------------------------------------------------
# Part 1: the expert.
# ---------------------------------------------------------------------------


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block: ``W2 (silu(W1 x) * W3 x)``.

    Parameters
    ----------
    d_model : int
        Input and output width.
    d_ff : int
        Hidden width.
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)  # gate projection
        self.w3 = nn.Linear(d_model, d_ff, bias=False)  # up projection
        self.w2 = nn.Linear(d_ff, d_model, bias=False)  # down projection

    def forward(self, x: Tensor) -> Tensor:
        """Apply the block.

        Parameters
        ----------
        x : Tensor
            Shape ``(..., d_model)``.

        Returns
        -------
        Tensor
            Shape ``(..., d_model)``.

        Notes
        -----
        Hints:

        - ``F.silu(a) = a * sigmoid(a)`` (also called Swish).
        - ``w1`` is the gate path, ``w3`` the linear path, ``w2`` projects back to ``d_model``.
        """
        raise NotImplementedError("TODO: return w2(silu(w1(x)) * w3(x))")


# ---------------------------------------------------------------------------
# Part 2: the router.
# ---------------------------------------------------------------------------


class TopKRouter(nn.Module):
    """Linear router that picks ``k`` of ``E`` experts per token.

    ``scores = softmax(W x)`` or ``sigmoid(W x)``. Experts are *selected* by
    ``topk(scores + bias)``, but the gate weights use the *unbiased* scores of the
    selected experts (DeepSeek-V3, Section 2.1.2). ``bias`` is a buffer, not a
    parameter: it is changed only by :func:`update_bias`, never by gradients.

    Parameters
    ----------
    d_model : int
        Token width.
    n_experts : int
        Number of routed experts ``E``.
    k : int
        Experts per token.
    score_func : {"softmax", "sigmoid"}, optional
        How to turn router logits into scores.
    normalize : bool, optional
        If True, rescale the ``k`` gate weights to sum to 1.
    """

    bias: Tensor

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        k: int,
        score_func: ScoreFunc = "softmax",
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.k = k
        self.score_func = score_func
        self.normalize = normalize
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.register_buffer("bias", torch.zeros(n_experts))

    def forward(self, x: Tensor) -> RouterOutput:
        """Route ``N`` tokens.

        Parameters
        ----------
        x : Tensor
            Tokens, shape ``(N, d_model)``.

        Returns
        -------
        RouterOutput
            ``weights`` and ``indices`` of shape ``(N, k)``, ``probs`` of shape
            ``(N, E)``.

        Notes
        -----
        Hints:

        - Pick experts with the *biased* scores but gather the gate weights from the *unbiased*
          scores. That is the trick that keeps the bias out of the forward math.
        - ``scores.gather(-1, indices)`` picks the scores of the chosen experts.
        - For sigmoid scores the rows do not sum to 1, so ``probs`` must divide by the row sum (a
          no-op for softmax).
        """
        raise NotImplementedError(
            "TODO: logits = gate(x); scores = softmax or sigmoid; indices = topk(scores + bias); "
            "weights = scores gathered at indices (optionally renormalised); probs = scores / row"
            " sum"
        )


# ---------------------------------------------------------------------------
# Part 3: balancing the load.
# ---------------------------------------------------------------------------


def expert_counts(indices: Tensor, n_experts: int) -> Tensor:
    """Count how many (token, slot) assignments each expert received.

    Parameters
    ----------
    indices : Tensor
        Chosen expert ids, shape ``(N, k)``.
    n_experts : int
        Number of experts ``E``.

    Returns
    -------
    Tensor
        Counts, shape ``(E,)``; they sum to ``N * k``.

    Notes
    -----
    Hints:

    - Flatten first: every (token, slot) pair is one assignment.

    Examples
    --------
    >>> expert_counts(torch.tensor([[0, 2], [2, 1]]), 4)
    tensor([1, 1, 2, 0])
    """
    raise NotImplementedError(
        "TODO: count occurrences of each expert id in indices with "
        "torch.bincount(minlength=n_experts)"
    )


def load_balancing_loss(probs: Tensor, indices: Tensor, n_experts: int) -> Tensor:
    """Switch-style auxiliary loss ``E * sum_i f_i * P_i``.

    ``f_i`` is the fraction of the ``N * k`` assignments that went to expert ``i``
    (a count, so it carries no gradient); ``P_i`` is the mean router probability of
    expert ``i``. The loss is 1 under perfectly uniform routing and grows as routing
    concentrates (Fedus et al., 2021, Eq. 4-6; DeepSeekMoE, Eq. 12-14).

    Parameters
    ----------
    probs : Tensor
        Router probabilities, shape ``(N, E)``, rows sum to 1.
    indices : Tensor
        Chosen expert ids, shape ``(N, k)``.
    n_experts : int
        Number of experts ``E``.

    Returns
    -------
    Tensor
        Scalar loss.

    Notes
    -----
    Hints:

    - ``f`` comes from integer counts, so it has no gradient; the gradient flows only through ``P``.
    - Divide counts by ``N * k`` (``indices.numel()``), not by ``N``, so that ``f`` sums to 1 and
      uniform routing gives a loss of exactly 1.

    Examples
    --------
    >>> probs = torch.tensor([[0.8, 0.2], [0.6, 0.4]])
    >>> load_balancing_loss(probs, torch.tensor([[0], [0]]), 2)
    tensor(1.4000)
    """
    raise NotImplementedError(
        "TODO: f = counts / (N * k); P = probs.mean(0); return E * sum(f * P)"
    )


def update_bias(bias: Tensor, counts: Tensor, step_size: float) -> Tensor:
    """Auxiliary-loss-free bias update: ``b_i += u * sign(mean(c) - c_i)``.

    Overloaded experts get a lower selection bias, underloaded ones a higher bias
    (Wang et al., 2024, Algorithm 1; DeepSeek-V3 uses ``u = 0.001``).

    Parameters
    ----------
    bias : Tensor
        Current biases, shape ``(E,)``.
    counts : Tensor
        Tokens per expert in the last batch, shape ``(E,)``.
    step_size : float
        Update speed ``u``.

    Returns
    -------
    Tensor
        New biases, shape ``(E,)``.

    Notes
    -----
    Hints:

    - Cast counts to float before taking the mean.
    - Only the sign of the load error matters, not its size.

    Examples
    --------
    >>> update_bias(torch.zeros(3), torch.tensor([10, 2, 6]), 0.1)
    tensor([-0.1000,  0.1000,  0.0000])
    """
    raise NotImplementedError(
        "TODO: return bias + step_size * sign(mean(counts) - counts) without modifying bias in "
        "place"
    )


# ---------------------------------------------------------------------------
# Part 4: the layer.
# ---------------------------------------------------------------------------


class MoELayer(nn.Module):
    """MoE feed-forward layer: ``y = shared(x) + sum_{e in topk(x)} g_e(x) * expert_e(x)``.

    Parameters
    ----------
    d_model : int
        Token width.
    d_ff : int
        Hidden width of each routed expert.
    n_experts : int
        Number of routed experts ``E``.
    k : int
        Routed experts per token.
    n_shared : int, optional
        Number of shared experts. They are fused into one SwiGLU of hidden width
        ``n_shared * d_ff`` (as in DeepSeek-V3). 0 disables them.
    score_func : {"softmax", "sigmoid"}, optional
        Router score function.
    normalize : bool, optional
        Renormalise the ``k`` gate weights to sum to 1.
    bias_update_rate : float, optional
        Step size ``u`` for :meth:`update_router_bias`.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int,
        k: int,
        n_shared: int = 0,
        score_func: ScoreFunc = "softmax",
        normalize: bool = True,
        bias_update_rate: float = 1e-3,
    ) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.bias_update_rate = bias_update_rate
        self.router = TopKRouter(d_model, n_experts, k, score_func, normalize)
        self.experts = nn.ModuleList(SwiGLU(d_model, d_ff) for _ in range(n_experts))
        self.shared = SwiGLU(d_model, n_shared * d_ff) if n_shared > 0 else None

    def forward(self, x: Tensor) -> MoEOutput:
        """Route every token to its experts and combine the outputs.

        Parameters
        ----------
        x : Tensor
            Shape ``(..., d_model)``.

        Returns
        -------
        MoEOutput
            Output of the same shape as ``x``, the auxiliary loss and expert counts.

        Notes
        -----
        Hints:

        - Flatten ``x`` to ``(N, d_model)`` and restore the shape at the end.
        - ``token, slot = torch.where(r.indices == e)`` gives the tokens routed to expert ``e`` and
          which of their k slots it was; the gate weight is ``r.weights[token, slot]``.
        - Use out-of-place ``y = y.index_add(0, token, ...)`` so autograd is simple.
        - The aux loss is :func:`load_balancing_loss` on the router's ``probs`` and ``indices``;
          counts come from :func:`expert_counts`.
        """
        raise NotImplementedError(
            "TODO: flatten tokens, route, for each expert run it on its tokens and index_add "
            "weight * output into y, add the shared expert, return MoEOutput(y, aux, counts)"
        )

    @torch.no_grad()
    def update_router_bias(self, counts: Tensor) -> None:
        """Apply one aux-loss-free bias step using this batch's expert counts.

        Parameters
        ----------
        counts : Tensor
            Tokens per expert, shape ``(E,)``, e.g. ``MoEOutput.counts``.
        """
        self.router.bias.copy_(update_bias(self.router.bias, counts, self.bias_update_rate))
