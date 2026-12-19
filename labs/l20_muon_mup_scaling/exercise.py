r"""L20 exercise: Muon, muP and IsoFLOP scaling.

Three parts, each a tool you use before a large pretraining run.

1. **Muon** (Keller Jordan et al., 2024, "Muon: An optimizer for hidden layers in neural
   networks", https://kellerjordan.github.io/posts/muon/). SGD momentum for each 2D hidden
   weight matrix, with the update replaced by an approximately orthogonal matrix from a
   quintic Newton-Schulz iteration. We use the update-RMS matching of Moonlight (Liu et al.,
   2025, "Muon is Scalable for LLM Training", arXiv:2502.16982): the orthogonal update is
   rescaled so its RMS is about 0.2, like AdamW, and Muon can use AdamW's learning rate. This is
   ``torch.optim.Muon(..., adjust_lr_fn="match_rms_adamw")``.
2. **muP** (Yang et al., 2022, "Tensor Programs V: Tuning Large Neural Networks via
   Zero-Shot Hyperparameter Transfer", arXiv:2203.03466, Table 3, Adam column). A width
   rule for init and per-layer learning rates so the best learning rate does not move with
   width. We check it with a coordinate check (Appendix D.1) and a learning-rate sweep.
3. **IsoFLOP scaling** (Hoffmann et al., 2022, "Training Compute-Optimal Large Language
   Models", arXiv:2203.15556). Approach 2: fit a parabola in :math:`\log N` to each
   fixed-compute curve, then a power law :math:`N_{opt} = k C^a`. Approach 3: fit
   :math:`L = E + A/N^\alpha + B/D^\beta` with a Huber loss on :math:`\log L`.

Fill in every function that raises ``NotImplementedError``. The models, data
generators, training loops and sweeps are given. Stepwise hints are in the README
("Hints"). Run the tests with::

    LAB_TARGET=exercise uv run pytest tests/labs/test_l20_muon_mup_scaling.py -q
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Literal, overload

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

NS_COEFFS = (3.4445, -4.7750, 2.0315)
MUON_RMS = 0.2
OptName = Literal["muon", "adamw"]
Param = Literal["sp", "mup"]


# =====================================================================================
# Part 1: Muon
# =====================================================================================


def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    r"""Approximately orthogonalize a matrix with Muon's quintic Newton-Schulz iteration.

    The iteration :math:`X \leftarrow aX + b(XX^\top)X + c(XX^\top)^2X` maps each singular
    value :math:`\sigma` to :math:`a\sigma + b\sigma^3 + c\sigma^5` and keeps the singular
    vectors. With :math:`(a, b, c) = (3.4445, -4.7750, 2.0315)` and 5 steps, every singular
    value that starts above about 0.003 (after normalization) ends in about
    :math:`[0.68, 1.20]`. So the result is close to the polar factor :math:`UV^\top` of
    :math:`G = U\Sigma V^\top`, but not equal to it.

    Source: Keller Jordan, "Muon: An optimizer for hidden layers in neural networks" (2024),
    https://kellerjordan.github.io/posts/muon/. We compute in float32 (the original runs in
    bfloat16 on GPU).

    Parameters
    ----------
    G : torch.Tensor
        A 2D matrix of shape ``(m, n)``.
    steps : int
        Number of Newton-Schulz steps.
    eps : float
        Added to the Frobenius norm before the division.

    Returns
    -------
    torch.Tensor
        Shape ``(m, n)``, same dtype as ``G``.

    Examples
    --------
    >>> G = torch.randn(32, 128, generator=torch.Generator().manual_seed(0))
    >>> s = torch.linalg.svdvals(newton_schulz5(G))
    >>> bool(s.min() > 0.6 and s.max() < 1.25)
    True
    """
    raise NotImplementedError("TODO: quintic Newton-Schulz so every singular value ends near 1")


def muon_update_scale(shape: torch.Size | tuple[int, ...], rms: float = MUON_RMS) -> float:
    r"""Factor that gives an orthogonalized ``(A, B)`` update an RMS of about ``rms``.

    The RMS (root mean square) entry of a semi-orthogonal matrix depends on its shape.
    This factor removes that dependence: after scaling, the RMS equals ``rms`` for any
    shape (Moonlight, arXiv:2502.16982, Section 2.2; the ``"match_rms_adamw"`` option of
    ``torch.optim.Muon``).

    Parameters
    ----------
    shape : torch.Size or tuple of int
        Shape ``(A, B)`` of the weight matrix.
    rms : float
        Target RMS of the update before the learning rate (0.2 in Moonlight).

    Returns
    -------
    float
        The scale factor.
    """
    raise NotImplementedError(
        "TODO: return the factor that gives an orthogonalized update of this shape an RMS of `rms`"
    )


class Muon(torch.optim.Optimizer):
    r"""Muon with Nesterov option, decoupled weight decay and update-RMS matching.

    For each 2D parameter :math:`W` with gradient :math:`G_t`:

    .. math::

        M_t = \mu M_{t-1} + G_t, \quad
        \tilde M_t = G_t + \mu M_t \text{ (Nesterov) or } M_t, \quad
        O_t = \mathrm{NS}_5(\tilde M_t),

    .. math::

        W_t = W_{t-1} - \eta\big(s(A, B)\, O_t + \lambda W_{t-1}\big),

    where :math:`s(A, B)` is :func:`muon_update_scale` for an :math:`A \times B` matrix.

    This is the M02 lesson's form. It gives the same step as
    ``torch.optim.Muon(params, lr, weight_decay, momentum, nesterov,
    adjust_lr_fn="match_rms_adamw")``, which keeps an exponential moving average of the
    gradient instead of a sum: the two buffers differ only by the factor
    :math:`1 - \mu`, and Newton-Schulz divides that out.

    Sources: Keller Jordan (2024), https://kellerjordan.github.io/posts/muon/; Liu et al.
    (2025), "Muon is Scalable for LLM Training", arXiv:2502.16982.

    Parameters
    ----------
    params : iterable of torch.nn.Parameter
        2D hidden weight matrices only.
    lr : float
        Learning rate :math:`\eta` (an AdamW-like value, thanks to RMS matching).
    momentum : float
        Momentum :math:`\mu`.
    nesterov : bool
        Orthogonalize :math:`G_t + \mu M_t` instead of :math:`M_t`.
    weight_decay : float
        Decoupled weight decay :math:`\lambda`.
    ns_steps : int
        Newton-Schulz steps.
    rms : float
        Target update RMS (see :func:`muon_update_scale`).

    Examples
    --------
    >>> w = nn.Parameter(torch.zeros(4, 8))
    >>> opt = Muon([w], lr=0.1)
    >>> w.grad = torch.randn(4, 8, generator=torch.Generator().manual_seed(0))
    >>> opt.step()
    >>> round(float(w.detach().pow(2).mean().sqrt() / 0.1), 1)  # update RMS / lr
    0.2
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 3e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        rms: float = MUON_RMS,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            rms=rms,
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"Muon is for 2D matrices only, got shape {tuple(p.shape)}")

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Take one Muon step for every parameter that has a gradient.

        Parameters
        ----------
        closure : callable, optional
            Re-evaluates the model and returns the loss (as in ``torch.optim``).

        Returns
        -------
        float or None
            The closure's loss, if a closure was given.
        """
        raise NotImplementedError(
            "TODO: momentum (+Nesterov), Newton-Schulz, weight decay, RMS-matched update"
        )


class TinyLM(nn.Module):
    """A one-block pre-norm causal transformer language model (provided).

    Parameter names matter for :func:`split_muon_params`: ``tok_embed`` and ``pos_embed``
    are embeddings, ``head`` is the output layer, and ``q, k, v, o, up, down`` are the 2D
    hidden matrices.

    Parameters
    ----------
    vocab : int
        Vocabulary size.
    d : int
        Model width.
    n_heads : int
        Attention heads.
    seq_len : int
        Maximum sequence length.
    """

    def __init__(self, vocab: int = 32, d: int = 64, n_heads: int = 4, seq_len: int = 32) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.tok_embed = nn.Embedding(vocab, d)
        self.pos_embed = nn.Embedding(seq_len, d)
        self.norm1 = nn.RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d)
        self.up = nn.Linear(d, 4 * d)
        self.down = nn.Linear(4 * d, d)
        self.norm_f = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Return next-token logits.

        Parameters
        ----------
        idx : torch.Tensor
            Token ids, shape ``(batch, T)``.

        Returns
        -------
        torch.Tensor
            Logits, shape ``(batch, T, vocab)``.
        """
        bsz, t = idx.shape
        x = self.tok_embed(idx) + self.pos_embed(torch.arange(t, device=idx.device))
        h = self.norm1(x)
        heads = [
            proj(h).view(bsz, t, self.n_heads, -1).transpose(1, 2)
            for proj in (self.q, self.k, self.v)
        ]
        att = F.scaled_dot_product_attention(*heads, is_causal=True)
        x = x + self.o(att.transpose(1, 2).reshape(bsz, t, -1))
        x = x + self.down(F.gelu(self.up(self.norm2(x))))
        return self.head(self.norm_f(x))


def markov_chain(vocab: int = 32, temperature: float = 0.5, seed: int = 0) -> torch.Tensor:
    """Return a fixed random first-order Markov transition matrix (provided).

    Parameters
    ----------
    vocab : int
        Number of states (tokens).
    temperature : float
        Lower is more predictable.
    seed : int
        Random seed.

    Returns
    -------
    torch.Tensor
        Shape ``(vocab, vocab)``; row ``i`` is ``P(next | current = i)``.
    """
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(vocab, vocab, generator=g) / temperature, dim=-1)


def markov_entropy(P: torch.Tensor) -> float:
    """Entropy rate (nats/token) of the chain under its stationary distribution (provided).

    This is the lowest loss any model can reach on :func:`sample_markov` data.

    Parameters
    ----------
    P : torch.Tensor
        Transition matrix.

    Returns
    -------
    float
        Entropy rate in nats.
    """
    pi = torch.ones(P.shape[0]) / P.shape[0]
    for _ in range(500):
        pi = pi @ P
    row_h = -(P * P.clamp_min(1e-30).log()).sum(-1)
    return float((pi * row_h).sum())


def sample_markov(
    P: torch.Tensor, n: int, seq_len: int, generator: torch.Generator
) -> torch.Tensor:
    """Sample ``n`` sequences of length ``seq_len + 1`` from the chain (provided).

    Parameters
    ----------
    P : torch.Tensor
        Transition matrix.
    n : int
        Number of sequences.
    seq_len : int
        Inputs have this length; one extra token is the last target.
    generator : torch.Generator
        Random generator.

    Returns
    -------
    torch.Tensor
        int64, shape ``(n, seq_len + 1)``.
    """
    x = torch.empty(n, seq_len + 1, dtype=torch.long)
    x[:, 0] = torch.randint(P.shape[0], (n,), generator=generator)
    for t in range(seq_len):
        x[:, t + 1] = torch.multinomial(P[x[:, t]], 1, generator=generator).squeeze(-1)
    return x


def split_muon_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split parameters into a Muon group and an AdamW group.

    Muon gets the 2D hidden weight matrices. AdamW gets everything else: embeddings, the
    output head (they are 2D too), norm gains and biases. A parameter counts as an
    embedding or head when its name contains ``"embed"`` or ``"head"``.

    Parameters
    ----------
    model : nn.Module
        The model.

    Returns
    -------
    tuple of (list of nn.Parameter, list of nn.Parameter)
        ``(muon_params, adamw_params)``, each parameter exactly once.

    Examples
    --------
    >>> muon, adamw = split_muon_params(TinyLM())
    >>> len(muon), len(adamw)
    (6, 8)
    """
    raise NotImplementedError(
        "TODO: Muon list = 2D hidden matrices; AdamW list = embeddings, head, norms and biases"
    )


def build_optimizers(
    model: nn.Module, optimizer: OptName, lr: float, weight_decay: float = 0.0
) -> list[torch.optim.Optimizer]:
    """Build the optimizers for :func:`train_tiny_lm`.

    ``"muon"``: :class:`Muon` on the hidden matrices plus ``torch.optim.AdamW`` on the rest,
    both with the same ``lr`` and ``weight_decay`` (RMS matching makes this work).
    ``"adamw"``: one ``torch.optim.AdamW`` on all parameters.

    Parameters
    ----------
    model : nn.Module
        The model.
    optimizer : {"muon", "adamw"}
        Which recipe.
    lr : float
        Learning rate.
    weight_decay : float
        Decoupled weight decay.

    Returns
    -------
    list of torch.optim.Optimizer
        Step all of them every iteration.
    """
    raise NotImplementedError(
        "TODO: 'muon' = Muon on hidden matrices + AdamW on the rest; 'adamw' = one AdamW for all"
    )


def train_tiny_lm(
    optimizer: OptName = "muon",
    steps: int = 60,
    lr: float = 1e-2,
    batch: int = 32,
    seq_len: int = 32,
    seed: int = 0,
) -> list[float]:
    """Train :class:`TinyLM` on Markov-chain data and return the loss per step (provided).

    Parameters
    ----------
    optimizer : {"muon", "adamw"}
        Which recipe (see :func:`build_optimizers`).
    steps : int
        Training steps; every step draws a fresh batch.
    lr : float
        Learning rate for all groups.
    batch : int
        Sequences per step.
    seq_len : int
        Sequence length.
    seed : int
        Seed for the init and the data.

    Returns
    -------
    list of float
        Training loss (nats/token) at each step.
    """
    torch.manual_seed(seed)
    model = TinyLM(seq_len=seq_len)
    P = markov_chain(seed=seed)
    gen = torch.Generator().manual_seed(seed + 1)
    opts = build_optimizers(model, optimizer, lr)
    losses = []
    for _ in range(steps):
        xy = sample_markov(P, batch, seq_len, gen)
        logits = model(xy[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xy[:, 1:].reshape(-1))
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        for opt in opts:
            opt.step()
        losses.append(loss.item())
    return losses


# =====================================================================================
# Part 2: muP
# =====================================================================================


class MLP(nn.Module):
    """A 2-hidden-layer ReLU MLP: ``inp`` (input weights), ``hidden``, ``out`` (provided).

    Width ``n`` is the hidden size; ``d_in`` and ``d_out`` stay fixed as ``n`` grows. In
    Tensor Programs V terms, ``inp.weight`` and all biases are vector-like "input weights
    and biases", ``hidden.weight`` is a matrix-like "hidden weight" and ``out.weight`` is
    the "output weight". Call :func:`init_mlp_` after construction.

    Parameters
    ----------
    width : int
        Hidden width ``n``.
    d_in : int
        Input size.
    d_out : int
        Number of classes.
    """

    def __init__(self, width: int, d_in: int = 16, d_out: int = 8) -> None:
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.hidden = nn.Linear(width, width)
        self.out = nn.Linear(width, d_out)

    def forward(self, x: torch.Tensor, return_hidden: bool = False) -> torch.Tensor | tuple:
        """Return logits, and optionally the last hidden activation.

        Parameters
        ----------
        x : torch.Tensor
            Inputs, shape ``(batch, d_in)``.
        return_hidden : bool
            Also return the post-ReLU output of ``hidden``.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Logits ``(batch, d_out)``, or ``(logits, h)`` with ``h`` of shape
            ``(batch, width)``.
        """
        h = F.relu(self.hidden(F.relu(self.inp(x))))
        logits = self.out(h)
        return (logits, h) if return_hidden else logits


def init_mlp_(mlp: MLP, parametrization: Param, base_width: int = 64) -> MLP:
    r"""Initialize ``mlp`` in place under SP or muP (Tensor Programs V, Table 3).

    SP: every weight is Gaussian with variance :math:`1/\mathrm{fan\_in}` (LeCun init).
    muP: follow the "Init. Var." row of Table 3 (Adam), as a ratio to ``base_width`` so
    that muP and SP give the same model at the base width. Biases start at 0 in both.

    Source: Yang et al. (2022), "Tensor Programs V", arXiv:2203.03466, Table 3.

    Parameters
    ----------
    mlp : MLP
        The model.
    parametrization : {"sp", "mup"}
        Which rule.
    base_width : int
        Width where muP and SP coincide.

    Returns
    -------
    MLP
        The same model, for chaining.
    """
    raise NotImplementedError(
        "TODO: init the weights by Table 3 (zero biases); muP must equal SP at base_width"
    )


def mlp_param_groups(
    mlp: MLP, lr: float, parametrization: Param, base_width: int = 64
) -> list[dict]:
    r"""Adam parameter groups under SP or muP (Tensor Programs V, Table 3, Adam LR column).

    SP: every parameter gets ``lr``. muP: follow the "Adam LR" row of Table 3, as a ratio to
    ``base_width`` so that every group gets ``lr`` at the base width.

    Parameters
    ----------
    mlp : MLP
        The model.
    lr : float
        Base learning rate (the one tuned at ``base_width``).
    parametrization : {"sp", "mup"}
        Which rule.
    base_width : int
        Width where muP and SP coincide.

    Returns
    -------
    list of dict
        Groups for ``torch.optim.Adam``; every parameter appears exactly once.
    """
    raise NotImplementedError(
        "TODO: return Adam groups; under muP the width-scaled weights get a smaller learning rate"
    )


def teacher_data(n: int = 256, d_in: int = 16, d_out: int = 8, seed: int = 0) -> tuple:
    """Return fixed classification data labelled by a random teacher MLP (provided).

    Parameters
    ----------
    n : int
        Number of examples.
    d_in : int
        Input size.
    d_out : int
        Number of classes.
    seed : int
        Random seed.

    Returns
    -------
    tuple of torch.Tensor
        ``(x, y)``: inputs ``(n, d_in)`` with unit-variance coordinates and int64 labels
        ``(n,)``.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d_in, generator=g)
    w1 = torch.randn(d_in, 64, generator=g) / math.sqrt(d_in)
    w2 = torch.randn(64, d_out, generator=g) / math.sqrt(64)
    y = (torch.tanh(x @ w1) @ w2).argmax(-1)
    return x, y


def train_mlp(
    width: int,
    parametrization: Param,
    lr: float,
    steps: int,
    base_width: int = 64,
    seed: int = 0,
) -> tuple[MLP, list[float]]:
    """Full-batch Adam training of a fresh :class:`MLP` on :func:`teacher_data` (provided).

    Parameters
    ----------
    width : int
        Hidden width.
    parametrization : {"sp", "mup"}
        Init and learning-rate rule.
    lr : float
        Base learning rate.
    steps : int
        Adam steps.
    base_width : int
        Width where muP and SP coincide.
    seed : int
        Seed for the init (the data seed is fixed).

    Returns
    -------
    tuple of (MLP, list of float)
        The trained model and the loss before each step plus the final loss
        (``steps + 1`` values).
    """
    x, y = teacher_data()
    torch.manual_seed(seed)
    mlp = init_mlp_(MLP(width), parametrization, base_width)
    opt = torch.optim.Adam(mlp_param_groups(mlp, lr, parametrization, base_width))
    losses = []
    for _ in range(steps):
        loss = F.cross_entropy(mlp(x), y)
        losses.append(loss.item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        losses.append(F.cross_entropy(mlp(x), y).item())
    return mlp, losses


def coord_check(
    parametrization: Param,
    widths: Iterable[int] = (64, 256, 1024),
    lr: float = 1e-2,
    steps: int = 5,
    base_width: int = 64,
    seed: int = 0,
) -> dict[int, dict[str, float]]:
    r"""Coordinate check: activation size after a few steps, for each width.

    For each width, train with :func:`train_mlp` for ``steps`` steps, then on the training
    inputs measure the RMS (root mean square, :math:`\sqrt{\mathrm{mean}(z^2)}`) of the last
    hidden activation ``h`` and of the logits. Under a correct muP these stay about constant
    as width grows. Under SP with Adam they grow with width.

    Source: Tensor Programs V, arXiv:2203.03466, Appendix D.1 ("Verifying muP
    Implementation via Coordinate Checking").

    Parameters
    ----------
    parametrization : {"sp", "mup"}
        Init and learning-rate rule.
    widths : iterable of int
        Widths to test.
    lr : float
        Base learning rate.
    steps : int
        Adam steps before measuring.
    base_width : int
        Width where muP and SP coincide.
    seed : int
        Init seed.

    Returns
    -------
    dict
        ``{width: {"hidden": rms_h, "logits": rms_logits}}``.
    """
    raise NotImplementedError(
        "TODO: per width, train a few steps, then measure RMS of hidden and logits"
    )


def lr_sweep(
    parametrization: Param,
    width: int,
    lrs: Iterable[float],
    steps: int = 10,
    base_width: int = 64,
    seed: int = 0,
) -> list[float]:
    """Return the final training loss for each learning rate (provided).

    Parameters
    ----------
    parametrization : {"sp", "mup"}
        Init and learning-rate rule.
    width : int
        Hidden width.
    lrs : iterable of float
        Base learning rates to try.
    steps : int
        Adam steps per run.
    base_width : int
        Width where muP and SP coincide.
    seed : int
        Init seed (the same for every learning rate).

    Returns
    -------
    list of float
        Final loss per learning rate; ``nan`` or ``inf`` become ``inf``.
    """
    finals = []
    for lr in lrs:
        _, losses = train_mlp(width, parametrization, lr, steps, base_width, seed)
        finals.append(losses[-1] if math.isfinite(losses[-1]) else math.inf)
    return finals


# =====================================================================================
# Part 3: IsoFLOP scaling
# =====================================================================================

CHINCHILLA = dict(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)
"""Hoffmann et al. (2022) Approach 3 fit, arXiv:2203.15556, Appendix D.2, Eq. 10."""


def chinchilla_loss(
    N: np.ndarray, D: np.ndarray, E: float, A: float, B: float, alpha: float, beta: float
) -> np.ndarray:
    r"""Chinchilla parametric loss :math:`L = E + A/N^\alpha + B/D^\beta` (provided).

    Parameters
    ----------
    N : numpy.ndarray
        Parameters.
    D : numpy.ndarray
        Training tokens.
    E, A, B, alpha, beta : float
        Law constants.

    Returns
    -------
    numpy.ndarray
        Loss in nats/token.

    Examples
    --------
    >>> round(float(chinchilla_loss(np.array(70e9), np.array(1.4e12), **CHINCHILLA)), 3)
    1.937
    """
    return E + A / N**alpha + B / D**beta


def compute_optimal_exponent(alpha: float, beta: float) -> float:
    r"""Return the exponent :math:`a` in :math:`N_{opt} \propto C^a` for the Chinchilla law.

    Minimize :math:`L(N, C/(6N))` over :math:`N` on paper (M12, "Deriving the
    compute-optimal split").

    Parameters
    ----------
    alpha, beta : float
        Law exponents.

    Returns
    -------
    float
        The exponent.

    Examples
    --------
    >>> round(compute_optimal_exponent(0.34, 0.28), 4)
    0.4516
    """
    raise NotImplementedError("TODO: return the exponent a in N_opt ~ C^a (derive it, M12)")


def make_isoflop_data(
    budgets: Iterable[float] = (1e18, 1e19, 1e20, 1e21),
    n_per_budget: int = 9,
    span: float = 10.0,
    noise: float = 0.003,
    law: dict | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Synthetic IsoFLOP sweep from a Chinchilla-form law plus noise (provided).

    For each budget :math:`C` the model sizes are log-spaced from :math:`N_c/\text{span}`
    to :math:`N_c \cdot \text{span}` around the 20-tokens-per-parameter guess
    :math:`N_c = \sqrt{C/120}` (not the true optimum, as in a real sweep). Then
    :math:`D = C/(6N)` and :math:`L = \text{law}(N, D) \cdot e^{\epsilon}` with
    :math:`\epsilon \sim \mathcal N(0, \text{noise}^2)`.

    Parameters
    ----------
    budgets : iterable of float
        Compute budgets in FLOPs.
    n_per_budget : int
        Model sizes per budget.
    span : float
        Ratio between the centre and the end of each size grid.
    noise : float
        Standard deviation of the multiplicative log-noise.
    law : dict, optional
        Keys ``E, A, B, alpha, beta``; default :data:`CHINCHILLA`.
    seed : int
        Noise seed.

    Returns
    -------
    tuple of numpy.ndarray
        ``(C, N, D, L)``, each of length ``len(budgets) * n_per_budget``.
    """
    law = CHINCHILLA if law is None else law
    rng = np.random.default_rng(seed)
    cs, ns = [], []
    for c in budgets:
        n_c = math.sqrt(c / 120)
        ns.append(np.geomspace(n_c / span, n_c * span, n_per_budget))
        cs.append(np.full(n_per_budget, float(c)))
    C, N = np.concatenate(cs), np.concatenate(ns)
    D = C / (6 * N)
    L = chinchilla_loss(N, D, **law) * np.exp(noise * rng.standard_normal(N.shape))
    return C, N, D, L


def parabola_argmin(x: np.ndarray, y: np.ndarray) -> float:
    r"""Fit :math:`y = p_2 x^2 + p_1 x + p_0` by least squares and return its minimizer.

    Hoffmann et al. (2022), arXiv:2203.15556, Section 3.2 (Approach 2) fit a parabola to
    each IsoFLOP curve, with :math:`x = \log N`.

    Parameters
    ----------
    x : numpy.ndarray
        Abscissae (here :math:`\log N`).
    y : numpy.ndarray
        Values (here the loss).

    Returns
    -------
    float
        The ``x`` of the vertex. Raises ``ValueError`` if the parabola opens downward.

    Examples
    --------
    >>> x = np.linspace(-2.0, 4.0, 7)
    >>> round(parabola_argmin(x, 3 * (x - 1.5) ** 2 + 2), 6)
    1.5
    """
    raise NotImplementedError(
        "TODO: least-squares parabola, return the x of its vertex; ValueError if it opens downward"
    )


def isoflop_optima(C: np.ndarray, N: np.ndarray, L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Loss-optimal model size for each compute budget (IsoFLOP, Approach 2).

    For each distinct budget, fit :func:`parabola_argmin` to (:math:`\ln N`, loss) and
    return :math:`N_{opt} = e^{x^*}`.

    Parameters
    ----------
    C, N, L : numpy.ndarray
        Budget, size and loss of every run.

    Returns
    -------
    tuple of numpy.ndarray
        ``(budgets, n_opt)``, budgets sorted ascending.
    """
    raise NotImplementedError("TODO: per budget, the loss-minimizing N from a parabola in log N")


def fit_power_law(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    r"""Fit :math:`y = k x^a` by least squares on :math:`\ln y = \ln k + a \ln x`.

    Parameters
    ----------
    x, y : numpy.ndarray
        Positive data (here budgets and optimal sizes).

    Returns
    -------
    tuple of float
        ``(k, a)``.

    Examples
    --------
    >>> x = np.array([1.0, 10.0, 100.0])
    >>> k, a = fit_power_law(x, 3 * x**0.5)
    >>> round(k, 6), round(a, 6)
    (3.0, 0.5)
    """
    raise NotImplementedError("TODO: fit y = k * x**a by least squares in log space; return (k, a)")


def fit_chinchilla_law(
    N: np.ndarray, D: np.ndarray, L: np.ndarray, delta: float = 1e-3
) -> dict[str, float]:
    r"""Fit :math:`L = E + A/N^\alpha + B/D^\beta` (Chinchilla Approach 3).

    Open-ended: choose your own method. No scipy: use ``torch.optim.LBFGS``, or a numpy
    grid search plus refinement, or anything else with numpy/torch. The tests check that
    the recovered :math:`\beta/(\alpha+\beta)` is close to the truth, that the fit
    predicts a larger run, and that four outlier runs (8% too high) do not pull
    :math:`E, \alpha, \beta` away. Hoffmann et al. (2022), arXiv:2203.15556, Appendix D.2,
    used a Huber loss on :math:`\log L` with :math:`\delta = 10^{-3}`; README Hint 8
    describes their method.

    Parameters
    ----------
    N, D, L : numpy.ndarray
        Size, tokens and final loss of every run.
    delta : float
        Huber threshold on the log-loss residual.

    Returns
    -------
    dict
        Keys ``E, A, B, alpha, beta``.
    """
    raise NotImplementedError(
        "TODO: fit E, A, B, alpha, beta; your method, but it must survive a few outlier runs"
    )
