"""Lab L07 reference: a Mixture-of-Experts (MoE) feed-forward layer.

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
import torch.nn.functional as F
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
        """
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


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
        """
        logits = self.gate(x)
        scores = logits.softmax(dim=-1) if self.score_func == "softmax" else logits.sigmoid()
        indices = (scores + self.bias).topk(self.k, dim=-1).indices
        weights = scores.gather(-1, indices)
        if self.normalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        probs = scores / scores.sum(dim=-1, keepdim=True)
        return RouterOutput(weights, indices, probs)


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

    Examples
    --------
    >>> expert_counts(torch.tensor([[0, 2], [2, 1]]), 4)
    tensor([1, 1, 2, 0])
    """
    return torch.bincount(indices.flatten(), minlength=n_experts)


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

    Examples
    --------
    >>> probs = torch.tensor([[0.8, 0.2], [0.6, 0.4]])
    >>> load_balancing_loss(probs, torch.tensor([[0], [0]]), 2)
    tensor(1.4000)
    """
    f = expert_counts(indices, n_experts).to(probs.dtype) / indices.numel()
    p_mean = probs.mean(dim=0)
    return n_experts * (f * p_mean).sum()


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

    Examples
    --------
    >>> update_bias(torch.zeros(3), torch.tensor([10, 2, 6]), 0.1)
    tensor([-0.1000,  0.1000,  0.0000])
    """
    c = counts.to(bias.dtype)
    return bias + step_size * torch.sign(c.mean() - c)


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
        """
        flat = x.reshape(-1, x.shape[-1])
        r = self.router(flat)
        y = torch.zeros_like(flat)
        # ponytail: python loop over experts; real kernels sort tokens by expert
        # and run one grouped GEMM (see M11), but the math is the same.
        for e, expert in enumerate(self.experts):
            token, slot = torch.where(r.indices == e)
            if token.numel() > 0:
                y = y.index_add(0, token, r.weights[token, slot, None] * expert(flat[token]))
        if self.shared is not None:
            y = y + self.shared(flat)
        aux = load_balancing_loss(r.probs, r.indices, self.n_experts)
        counts = expert_counts(r.indices, self.n_experts)
        return MoEOutput(y.reshape(x.shape), aux, counts)

    @torch.no_grad()
    def update_router_bias(self, counts: Tensor) -> None:
        """Apply one aux-loss-free bias step using this batch's expert counts.

        Parameters
        ----------
        counts : Tensor
            Tokens per expert, shape ``(E,)``, e.g. ``MoEOutput.counts``.
        """
        self.router.bias.copy_(update_bias(self.router.bias, counts, self.bias_update_rate))
