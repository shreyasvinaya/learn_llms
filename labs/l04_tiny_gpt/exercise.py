"""L04 exercise: a tiny modern decoder-only GPT and its training loop.

Architecture (Llama-style): token embedding -> N x [RMSNorm -> GQA+RoPE attention ->
residual -> RMSNorm -> SwiGLU MLP -> residual] -> RMSNorm -> LM head.
Training: AdamW with decoupled weight decay, linear warmup + cosine or WSD schedule,
global-norm gradient clipping, character-level data.

Fill in every function that raises ``NotImplementedError``. The tokenizer, batching,
RoPE helpers, config and GQA ``Attention`` are given (you built attention in lab L03).

References
----------
- Zhang & Sennrich 2019, "Root Mean Square Layer Normalization", arXiv:1910.07467.
- Shazeer 2020, "GLU Variants Improve Transformer", arXiv:2002.05202.
- Su et al. 2021, "RoFormer", arXiv:2104.09864.
- Ainslie et al. 2023, "GQA", arXiv:2305.13245.
- Loshchilov & Hutter 2019, "Decoupled Weight Decay Regularization", arXiv:1711.05101.
- Loshchilov & Hutter 2017, "SGDR: Stochastic Gradient Descent with Warm Restarts",
  arXiv:1608.03983 (cosine schedule).
- Hu et al. 2024, "MiniCPM", arXiv:2404.06395 (warmup-stable-decay schedule).
- Pascanu et al. 2013, "On the difficulty of training RNNs", arXiv:1211.5063 (clipping).
"""

import math  # noqa: F401  (you will need math.cos and math.pi)
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ---------------------------------------------------------------- given helpers

TEXT = (
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "The slings and arrows of outrageous fortune,\n"
    "Or to take arms against a sea of troubles\n"
    "And by opposing end them. To die: to sleep;\n"
    "No more; and by a sleep to say we end\n"
    "The heart-ache and the thousand natural shocks\n"
    "That flesh is heir to, 'tis a consummation\n"
    "Devoutly to be wish'd. To die, to sleep;\n"
    "To sleep: perchance to dream: ay, there's the rub;\n"
    "For in that sleep of death what dreams may come\n"
    "When we have shuffled off this mortal coil,\n"
    "Must give us pause.\n"
)
"""Built-in training text (Shakespeare, Hamlet III.1, public domain)."""


class CharTokenizer:
    """Character-level tokenizer built from a text.

    Parameters
    ----------
    text : str
        Text whose distinct characters form the vocabulary.

    Examples
    --------
    >>> tok = CharTokenizer("abca")
    >>> tok.decode(tok.encode("cab"))
    'cab'
    """

    def __init__(self, text: str) -> None:
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        """Number of distinct characters."""
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        """Map a string to token ids."""
        return [self.stoi[c] for c in s]

    def decode(self, ids: Iterable[int]) -> str:
        """Map token ids back to a string."""
        return "".join(self.chars[i] for i in ids)


def get_batch(
    data: Tensor, batch_size: int, seq_len: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """Sample random windows: inputs ``x`` and next-token targets ``y`` (shifted by one).

    Parameters
    ----------
    data : Tensor
        1-D long tensor of token ids.
    batch_size : int
        Number of windows.
    seq_len : int
        Window length.
    generator : torch.Generator
        RNG for reproducible sampling.

    Returns
    -------
    tuple of Tensor
        ``(x, y)``, each of shape ``(batch_size, seq_len)``.
    """
    starts = torch.randint(len(data) - seq_len - 1, (batch_size,), generator=generator)
    x = torch.stack([data[s : s + seq_len] for s in starts])
    y = torch.stack([data[s + 1 : s + seq_len + 1] for s in starts])
    return x, y


def rope_cos_sin(
    seq_len: int, head_dim: int, base: float, device: torch.device
) -> tuple[Tensor, Tensor]:
    """RoPE angle table, half-split convention (see lab L03)."""
    inv_freq = base ** (-torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    angles = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate feature pairs ``(i, i + d/2)`` by position angles (see lab L03)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


@dataclass
class GPTConfig:
    """Hyperparameters of the tiny GPT.

    Parameters
    ----------
    vocab_size : int
        Vocabulary size ``V``.
    d_model : int
        Residual width ``d``.
    n_layers : int
        Number of transformer blocks ``L``.
    n_heads : int
        Query heads ``H``; ``head_dim = d / H``.
    n_kv_heads : int
        Key/value heads ``H_kv`` (GQA).
    ffn_hidden : int
        SwiGLU hidden width ``f``.
    max_seq_len : int
        Longest sequence the model is used with.
    rope_base : float
        RoPE base.
    tie_embeddings : bool
        Share the embedding matrix with the LM head.
    """

    vocab_size: int = 64
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 2
    ffn_hidden: int = 172
    max_seq_len: int = 64
    rope_base: float = 10000.0
    tie_embeddings: bool = False


class Attention(nn.Module):
    """Causal GQA self-attention with RoPE (built in lab L03; given here).

    Parameters
    ----------
    cfg : GPTConfig
        Model config.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_heads, self.n_kv_heads = cfg.n_heads, cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.rope_base = cfg.rope_base
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Map ``(B, T, d)`` to ``(B, T, d)``."""
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = rope_cos_sin(t, self.head_dim, self.rope_base, x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = self.n_heads // self.n_kv_heads
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(b, t, -1))


# ---------------------------------------------------------------- model parts


class RMSNorm(nn.Module):
    r"""Root-mean-square norm: :math:`y = x / \sqrt{\mathrm{mean}(x^2) + \epsilon} \cdot g`.

    Zhang & Sennrich 2019, Eq. 4 (no mean subtraction, no bias).

    Parameters
    ----------
    dim : int
        Size of the last dimension.
    eps : float
        Added inside the square root for stability.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        """Normalize over the last dimension (in float32) and scale by ``weight``.

        Hints
        -----
        Cast to float32 first (bf16 squares lose precision). Mean of x**2 over the last dim with
        keepdim=True, add eps, take the reciprocal square root (torch.rsqrt), multiply. Cast back
        to x.dtype, then multiply by self.weight. Do not subtract the mean: that is LayerNorm.
        """
        raise NotImplementedError(
            "TODO: x * rsqrt(mean(x**2, -1) + eps) * weight, computed in float32"
        )


class SwiGLU(nn.Module):
    r"""Gated MLP: :math:`W_2(\mathrm{SiLU}(W_1 x) \odot W_3 x)` (Shazeer 2020, Eq. 6).

    Parameters
    ----------
    d_model : int
        Input/output width.
    hidden : int
        Hidden width (about ``8/3 * d_model`` keeps the cost of a 4x GELU MLP).
    """

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Map ``(..., d_model)`` to ``(..., d_model)``.

        Hints
        -----
        Two parallel projections of x: the gate goes through F.silu, the other (up) does not.
        Multiply them elementwise, then project down.
        """
        raise NotImplementedError("TODO: w_down(silu(w_gate(x)) * w_up(x))")


class Block(nn.Module):
    """Pre-norm transformer block: ``x + attn(norm(x))`` then ``x + mlp(norm(x))``.

    Parameters
    ----------
    cfg : GPTConfig
        Model config.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.ffn_hidden)

    def forward(self, x: Tensor) -> Tensor:
        """Map ``(B, T, d)`` to ``(B, T, d)``.

        Hints
        -----
        Pre-norm: normalize the *input* of each sublayer, never the residual stream itself.
        Two residual additions: one around attention, one around the MLP.
        """
        raise NotImplementedError("TODO: x = x + attn(attn_norm(x)); return x + mlp(mlp_norm(x))")


class GPT(nn.Module):
    """Decoder-only language model.

    Parameters
    ----------
    cfg : GPTConfig
        Model config.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        for m in self.modules():
            if isinstance(m, nn.Linear | nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Compute next-token logits and, if ``targets`` is given, the mean cross-entropy.

        Hints
        -----
        embed -> every block in order -> final norm -> lm_head. For the loss, flatten logits
        to (B*T, V) and targets to (B*T,) and use F.cross_entropy (mean over tokens).

        Parameters
        ----------
        idx : Tensor
            Token ids, shape ``(B, T)``.
        targets : Tensor or None
            Next-token ids, shape ``(B, T)``.

        Returns
        -------
        tuple
            ``(logits, loss)``: logits ``(B, T, V)``; loss is a scalar tensor or ``None``.
        """
        raise NotImplementedError(
            "TODO: embed -> blocks -> norm -> lm_head; cross_entropy if targets"
        )


def count_parameters(cfg: GPTConfig) -> int:
    """Count the parameters of ``GPT(cfg)`` from the config alone.

    Per block: attention ``d*H*h + 2*d*H_kv*h + H*h*d`` (``h = d/H``), SwiGLU ``3*d*f``,
    two RMSNorm gains ``2*d``. Plus embedding ``V*d``, final norm ``d`` and an LM head
    ``V*d`` unless tied.

    Hints
    -----
    Write the count of every weight matrix as (in_features * out_features); none have biases.
    With GQA, wk and wv output n_kv_heads * head_dim features, not d_model.
    When tie_embeddings is True the LM head adds nothing.

    Parameters
    ----------
    cfg : GPTConfig
        Model config.

    Returns
    -------
    int
        Total number of parameters (tied weights counted once).
    """
    raise NotImplementedError(
        "TODO: sum embed + L * (attn + 3*d*f + 2*d) + final norm + (head unless tied)"
    )


# ---------------------------------------------------------------- optimization


def cosine_lr(step: int, max_lr: float, min_lr: float, warmup: int, total: int) -> float:
    """Linear warmup to ``max_lr``, then cosine decay to ``min_lr`` at ``total``.

    ``lr = max_lr * (step + 1) / warmup`` for ``step < warmup``; afterwards
    ``min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * p))`` with
    ``p = (step - warmup) / (total - warmup)`` clamped to ``[0, 1]`` (Loshchilov & Hutter 2017).

    Hints
    -----
    Two phases. Warmup is 1-based so step 0 already has a non-zero lr: max_lr * (step+1)/warmup.
    After warmup compute progress p in [0, 1] (clamp it so steps past total stay at min_lr)
    and use the half-cosine formula in the summary.

    Parameters
    ----------
    step : int
        Current optimizer step, starting at 0.
    max_lr : float
        Peak learning rate.
    min_lr : float
        Final learning rate.
    warmup : int
        Warmup steps.
    total : int
        Step at which the decay reaches ``min_lr``.

    Returns
    -------
    float
        Learning rate for this step.
    """
    raise NotImplementedError(
        "TODO: linear warmup, then min_lr + 0.5*(max_lr-min_lr)*(1+cos(pi*p))"
    )


def wsd_lr(
    step: int, max_lr: float, min_lr: float, warmup: int, total: int, decay_frac: float = 0.2
) -> float:
    """Warmup-stable-decay: warmup, hold ``max_lr``, then linear decay over the last part.

    The decay phase covers the last ``decay_frac * total`` steps and ends at ``min_lr`` at
    ``total``. WSD comes from Hu et al. 2024 (MiniCPM); the linear cooldown used here is
    one of the shapes Hägele et al. 2024 (arXiv:2405.18392) studied. The stable phase
    lets you branch off a decayed checkpoint at any time without planning the run length
    in advance.

    Hints
    -----
    Same warmup as cosine_lr. decay_start = total - int(decay_frac * total). Before it the lr
    is max_lr; from it to total interpolate linearly from max_lr to min_lr; clamp after total.

    Parameters
    ----------
    step : int
        Current optimizer step, starting at 0.
    max_lr : float
        Peak learning rate.
    min_lr : float
        Final learning rate.
    warmup : int
        Warmup steps (same linear warmup as :func:`cosine_lr`).
    total : int
        Last step of the schedule.
    decay_frac : float
        Fraction of ``total`` spent in the decay phase.

    Returns
    -------
    float
        Learning rate for this step.
    """
    raise NotImplementedError(
        "TODO: warmup, hold max_lr, linear decay to min_lr over the last decay_frac*total steps"
    )


def adamw_step(
    params: list[Tensor],
    grads: list[Tensor],
    exp_avgs: list[Tensor],
    exp_avg_sqs: list[Tensor],
    step: int,
    lr: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 0.1,
) -> None:
    r"""One in-place AdamW update (Loshchilov & Hutter 2019, Algorithm 2).

    For each parameter :math:`\theta`:
    :math:`\theta \leftarrow \theta(1 - \eta\lambda)`,
    :math:`m \leftarrow \beta_1 m + (1-\beta_1) g`,
    :math:`v \leftarrow \beta_2 v + (1-\beta_2) g^2`,
    :math:`\theta \leftarrow \theta - \eta\,\hat m / (\sqrt{\hat v} + \epsilon)` with
    bias corrections :math:`\hat m = m/(1-\beta_1^t)`, :math:`\hat v = v/(1-\beta_2^t)`.
    Same as ``torch.optim.AdamW``.

    Hints
    -----
    Work under torch.no_grad() and update tensors in place (mul_, lerp_, addcmul_, sub_).
    Order as in torch: decay p first (p *= 1 - lr*wd), then update m and v, then the
    bias-corrected Adam step. The weight decay is NOT added to the gradient (that is L2
    regularization in Adam, which AdamW fixes).

    Parameters
    ----------
    params : list of Tensor
        Parameters, updated in place.
    grads : list of Tensor
        Gradients, one per parameter.
    exp_avgs : list of Tensor
        First moments ``m`` (start at zeros), updated in place.
    exp_avg_sqs : list of Tensor
        Second moments ``v`` (start at zeros), updated in place.
    step : int
        1-based step count ``t`` used for bias correction.
    lr : float
        Learning rate ``eta``.
    betas : tuple of float
        ``(beta1, beta2)``.
    eps : float
        Denominator epsilon.
    weight_decay : float
        Decoupled weight decay ``lambda`` (multiplied by ``lr``).
    """
    raise NotImplementedError(
        "TODO: decoupled decay, update m and v, bias-correct, p -= lr*m_hat/(sqrt(v_hat)+eps)"
    )


def clip_grad_norm(params: Iterable[nn.Parameter], max_norm: float) -> Tensor:
    r"""Scale all gradients so their global L2 norm is at most ``max_norm``.

    Global norm :math:`\|g\| = \sqrt{\sum_p \|g_p\|^2}`; if it exceeds ``max_norm`` every
    gradient is multiplied by ``max_norm / (\|g\| + 10^{-6})`` (Pascanu et al. 2013).

    Hints
    -----
    Collect the grads that are not None. The global norm is the L2 norm of the vector of
    per-tensor L2 norms (torch.linalg.vector_norm). scale = max_norm / (norm + 1e-6),
    clamped to at most 1 so small gradients are never scaled up. Multiply in place.

    Parameters
    ----------
    params : iterable of nn.Parameter
        Parameters whose ``.grad`` is clipped in place (``None`` grads are skipped).
    max_norm : float
        Maximum allowed global norm.

    Returns
    -------
    Tensor
        The global norm *before* clipping (log it: spikes warn of instability).
    """
    raise NotImplementedError(
        "TODO: global L2 norm over all grads; scale by min(1, max_norm/(norm+1e-6)) in place"
    )


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Split parameters into a decayed group (matrices) and a non-decayed group (vectors).

    Weight decay is applied to 2-D weights (linear layers, embeddings) only; norm gains
    and biases are not decayed.

    Hints
    -----
    Use model.parameters() (it yields a tied weight once). Split by p.dim(): matrices
    (dim >= 2) get weight_decay, vectors (norm gains) get 0.0. Return a list of two dicts
    with keys "params" and "weight_decay".

    Parameters
    ----------
    model : nn.Module
        The model.
    weight_decay : float
        Decay for the matrix group.

    Returns
    -------
    list of dict
        Two param groups for ``torch.optim.AdamW``.
    """
    raise NotImplementedError("TODO: two AdamW groups split by p.dim() >= 2")


def train(
    cfg: GPTConfig,
    text: str = TEXT,
    steps: int = 200,
    batch_size: int = 16,
    seq_len: int = 32,
    max_lr: float = 3e-3,
    min_lr: float = 3e-4,
    warmup: int = 20,
    schedule: str = "cosine",
    weight_decay: float = 0.1,
    max_grad_norm: float = 1.0,
    seed: int = 0,
) -> tuple[GPT, list[float]]:
    """Train ``GPT(cfg)`` on ``text`` with AdamW, an LR schedule and gradient clipping.

    ``cfg.vocab_size`` is overwritten with the tokenizer's vocabulary size.

    Hints
    -----
    1. Seed torch and make a torch.Generator for get_batch. Build CharTokenizer(text),
       set cfg.vocab_size, encode text to a long tensor, build GPT(cfg).
    2. torch.optim.AdamW(param_groups(...), betas=(0.9, 0.95)).
    3. Each step: compute lr from the schedule and write it into every param group,
       sample a batch, forward, zero_grad, backward, clip_grad_norm, opt.step(),
       append loss.item().

    Parameters
    ----------
    cfg : GPTConfig
        Model config.
    text : str
        Training text (character-level).
    steps : int
        Optimizer steps.
    batch_size : int
        Sequences per step.
    seq_len : int
        Tokens per sequence.
    max_lr : float
        Peak learning rate.
    min_lr : float
        Final learning rate.
    warmup : int
        Warmup steps.
    schedule : str
        ``"cosine"`` or ``"wsd"``.
    weight_decay : float
        AdamW decoupled weight decay for matrices.
    max_grad_norm : float
        Gradient clipping threshold.
    seed : int
        Seed for init and batch sampling.

    Returns
    -------
    tuple
        ``(model, losses)`` with one training loss per step.
    """
    raise NotImplementedError(
        "TODO: AdamW + schedule + clipping loop over get_batch; return (model, losses)"
    )
