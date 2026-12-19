r"""L19 exercise: FlashAttention, mixed precision and profiling.

Six parts:

1. **FlashAttention forward.** Attention computed tile by tile with an online
   softmax, so the :math:`T \times T` score matrix never exists in memory. Causal
   attention skips key blocks that lie fully in the future. Sources: Dao et al.,
   "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
   arXiv:2205.14135 (Algorithm 1: tiling and online softmax), in the loop order of
   FlashAttention-2, arXiv:2307.08691 (Algorithm 1: query blocks outside).
2. **Backward with recomputation.** The backward pass rebuilds each probability tile
   from :math:`Q`, :math:`K` and the saved log-sum-exp. Source: Dao,
   "FlashAttention-2: Faster Attention with Better Parallelism and Work
   Partitioning", arXiv:2307.08691 (Algorithm 2).
3. **Memory.** Bytes that naive and flash attention keep for the backward pass.
4. **Precision.** bf16 vs fp32 accumulators, and fp16 overflow vs bf16 range.
5. **Profiling.** ``torch.profiler`` on a tiny training step with a planted
   data-loader stall. Docs: https://pytorch.org/docs/stable/profiler.html
6. **MFU.** Model FLOPs utilization of the measured step. FLOPs per token follow the
   PaLM convention (Chowdhery et al., "PaLM: Scaling Language Modeling with
   Pathways", arXiv:2204.02311, Appendix B).

Fill in every function that raises ``NotImplementedError``. The tile-mask helper,
the tiny model, the dataset with the planted stall, the loader, ``relative_error``
and ``matmul_params`` are given. Step-by-step hints are in the README. Run the
tests with::

    LAB_TARGET=exercise uv run pytest tests/labs/test_l19_flash_profiling.py -q
"""

from __future__ import annotations

import math  # noqa: F401  (math.ceil, math.sqrt)
import time
from collections.abc import Iterable, Iterator  # noqa: F401  (Iterator: for iter(loader))
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.profiler import ProfilerActivity, profile, record_function  # noqa: F401
from torch.utils.data import DataLoader, Dataset

LABELS = ("data", "forward", "backward", "optimizer")


# =============================================================== part 1: forward


def block_pairs(
    t_q: int, t_k: int, block_q: int, block_k: int, causal: bool
) -> list[tuple[int, int]]:
    """List the (query block, key block) pairs that attention must compute.

    Query block ``i`` covers rows ``[i * block_q, min((i + 1) * block_q, t_q))``.
    Key block ``j`` covers columns ``[j * block_k, min((j + 1) * block_k, t_k))``.
    Without a causal mask every pair is needed. With a causal mask (query ``r`` may
    see key ``c`` only when ``c <= r``) a pair is needed only if at least one of its
    entries is visible; pairs fully in the future are skipped. Block skipping is how
    causal FlashAttention does about half the work (FlashAttention-2, Section
    3.1.1, "Causal masking", arXiv:2307.08691).

    Parameters
    ----------
    t_q, t_k : int
        Query and key lengths. A causal mask needs ``t_q == t_k``.
    block_q, block_k : int
        Tile sizes along queries and keys.
    causal : bool
        Whether a causal mask is applied.

    Returns
    -------
    list of tuple of int
        Pairs ``(i, j)``, sorted by ``i`` then ``j``.

    Examples
    --------
    >>> block_pairs(4, 4, 2, 2, causal=True)
    [(0, 0), (1, 0), (1, 1)]
    >>> len(block_pairs(5, 5, 2, 2, causal=False))
    9
    """
    raise NotImplementedError(
        "TODO: list the (query block, key block) pairs to compute; with a causal mask skip pairs "
        "whose keys are all in the future, keep every pair that has at least one visible entry"
    )


def _compute_dtype(x: Tensor) -> torch.dtype:
    """Return float64 for float64 inputs, else float32 (the accumulator dtype)."""
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _tile_mask(r0: int, r1: int, c0: int, c1: int, device: torch.device) -> Tensor:
    """Return a ``(r1 - r0, c1 - c0)`` bool mask, True where key ``c`` > query ``r``."""
    rows = torch.arange(r0, r1, device=device)[:, None]
    cols = torch.arange(c0, c1, device=device)[None, :]
    return cols > rows


def flash_attention_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    causal: bool = False,
    block_q: int = 32,
    block_k: int = 32,
) -> tuple[Tensor, Tensor]:
    r"""Exact attention computed tile by tile with an online softmax.

    For each query block keep three running values per row: the max :math:`m`,
    the normalizer :math:`\ell` and the unnormalized output. Stream over the key
    blocks returned by :func:`block_pairs`, rescale the old values when the max
    grows, and divide by :math:`\ell` once at the end. Scores use the scale
    :math:`1/\sqrt{d}`. Math runs in float32 (float64 for float64 inputs), like
    the fp32 accumulators of the real kernel. Source: FlashAttention-2,
    Algorithm 1 (arXiv:2307.08691): query blocks in the outer loop, one division
    by :math:`\ell` at the end, and the row log-sum-exp saved. The online
    softmax itself is from FlashAttention, Algorithm 1 (arXiv:2205.14135).

    Parameters
    ----------
    q : Tensor
        Queries, shape ``(B, H, T_q, d)``.
    k, v : Tensor
        Keys and values, shape ``(B, H, T_k, d)``.
    causal : bool
        Apply a causal mask (needs ``T_q == T_k``).
    block_q, block_k : int
        Tile sizes. ``T`` need not be a multiple of them.

    Returns
    -------
    out : Tensor
        Shape ``(B, H, T_q, d)``, dtype of ``q``.
    lse : Tensor
        Log-sum-exp of each row of scaled scores, shape ``(B, H, T_q)``, float32
        (float64 for float64 inputs).

    Examples
    --------
    >>> import torch
    >>> q, k, v = (torch.randn(1, 2, 10, 4) for _ in range(3))
    >>> out, lse = flash_attention_forward(q, k, v, causal=True, block_q=4, block_k=3)
    >>> ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    >>> bool(torch.allclose(out, ref, atol=1e-5)), tuple(lse.shape)
    (True, (1, 2, 10))
    """
    raise NotImplementedError(
        "TODO: loop over query blocks and the key blocks from block_pairs, keep a running max, "
        "normalizer and output per row (online softmax), mask inside diagonal tiles; return (out,"
        " lse) that match scaled_dot_product_attention"
    )


# =============================================================== part 2: backward


def flash_attention_backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    lse: Tensor,
    grad_out: Tensor,
    causal: bool = False,
    block_q: int = 32,
    block_k: int = 32,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Gradients of attention, recomputing each probability tile.

    Nothing of size :math:`T \times T` is stored. For each (query block, key
    block) pair, rebuild the scores from :math:`Q` and :math:`K`, turn them into
    probabilities with the saved ``lse``, and add this tile's share to
    :math:`dQ`, :math:`dK` and :math:`dV`. The softmax gradient needs one extra
    number per query row, called :math:`D` in the paper (see the README Hints). Source:
    FlashAttention-2, Algorithm 2 (arXiv:2307.08691).

    Parameters
    ----------
    q, k, v : Tensor
        Forward inputs, shapes ``(B, H, T_q, d)`` and ``(B, H, T_k, d)``.
    out : Tensor
        Forward output, ``(B, H, T_q, d)``.
    lse : Tensor
        Saved log-sum-exp, ``(B, H, T_q)``.
    grad_out : Tensor
        Gradient of the loss with respect to ``out``.
    causal : bool
        Whether the forward used a causal mask.
    block_q, block_k : int
        Tile sizes.

    Returns
    -------
    tuple of Tensor
        ``(dq, dk, dv)`` with the dtypes of ``q``, ``k``, ``v``.

    Examples
    --------
    >>> import torch
    >>> q, k, v, do = (torch.randn(1, 1, 6, 4, dtype=torch.float64) for _ in range(4))
    >>> out, lse = flash_attention_forward(q, k, v, block_q=4, block_k=4)
    >>> dq, dk, dv = flash_attention_backward(q, k, v, out, lse, do, block_q=4, block_k=4)
    >>> tuple(dk.shape)
    (1, 1, 6, 4)
    """
    raise NotImplementedError(
        "TODO: for each tile pair, rebuild the probabilities from q, k and the saved lse (no T x "
        "T tensor), and add the tile's share to dq, dk, dv; results must match autograd"
    )


class FlashAttentionFunction(torch.autograd.Function):
    """Autograd wrapper: tiled forward, recompute backward.

    ``forward`` saves only ``q, k, v, out, lse`` with ``ctx.save_for_backward``.
    No tensor of size ``T x T`` is kept for the backward pass. Sources:
    arXiv:2205.14135 and arXiv:2307.08691; custom functions follow
    https://pytorch.org/docs/stable/notes/extending.html
    """

    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        causal: bool,
        block_q: int,
        block_k: int,
    ) -> Tensor:
        """Run :func:`flash_attention_forward` and save what backward needs."""
        raise NotImplementedError(
            "TODO: run flash_attention_forward, save q, k, v, out and lse with "
            "ctx.save_for_backward (nothing of size T x T), keep causal and block sizes on ctx, "
            "return out"
        )

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor, Tensor, Tensor, None, None, None]:
        """Run :func:`flash_attention_backward` on the saved tensors."""
        raise NotImplementedError(
            "TODO: read the saved tensors, call flash_attention_backward, return (dq, dk, dv, "
            "None, None, None)"
        )


def flash_attention(
    q: Tensor, k: Tensor, v: Tensor, causal: bool = False, block_q: int = 32, block_k: int = 32
) -> Tensor:
    """Differentiable FlashAttention (tiled forward, recompute backward).

    Parameters
    ----------
    q, k, v : Tensor
        Shapes ``(B, H, T_q, d)`` and ``(B, H, T_k, d)``.
    causal : bool
        Apply a causal mask.
    block_q, block_k : int
        Tile sizes.

    Returns
    -------
    Tensor
        Attention output, ``(B, H, T_q, d)``.

    Examples
    --------
    >>> import torch
    >>> q = torch.randn(1, 1, 5, 4, requires_grad=True)
    >>> flash_attention(q, q, q, causal=True, block_q=2, block_k=2).sum().backward()
    >>> tuple(q.grad.shape)
    (1, 1, 5, 4)
    """
    out = FlashAttentionFunction.apply(q, k, v, causal, block_q, block_k)
    assert isinstance(out, Tensor)
    return out


# =============================================================== part 3: memory


def attention_extra_memory_bytes(
    b: int, h: int, t: int, d: int, dtype: torch.dtype
) -> dict[str, int]:
    r"""Bytes that attention keeps for the backward pass, beyond Q, K, V and O.

    Naive attention (autograd through ``softmax(Q K^T / sqrt(d)) V``) keeps the
    probability matrix :math:`P`, one :math:`T \times T` matrix per head, in
    ``dtype``. FlashAttention-2 keeps only the log-sum-exp, one float32 number per
    query row (arXiv:2307.08691, Algorithm 1; FlashAttention-1 kept two, the max
    :math:`m` and the sum :math:`\ell`, arXiv:2205.14135). ``d`` does not appear
    in either answer: the extra memory does not depend on the head dimension.

    Parameters
    ----------
    b, h, t, d : int
        Batch size, heads, sequence length, head dimension.
    dtype : torch.dtype
        Dtype of the activations.

    Returns
    -------
    dict of str to int
        ``{"naive": bytes, "flash": bytes}``.

    Examples
    --------
    >>> import torch
    >>> m = attention_extra_memory_bytes(1, 64, 32768, 128, torch.bfloat16)
    >>> m["naive"] / 2**30, m["flash"] / 2**20
    (128.0, 8.0)
    """
    raise NotImplementedError(
        "TODO: return the extra bytes that naive and flash attention keep for the backward "
        "pass (beyond Q, K, V and O); the answer must not depend on d"
    )


# =============================================================== part 4: precision


def relative_error(x: Tensor, ref: Tensor) -> float:
    """Return ``||x - ref|| / ||ref||`` computed in float64.

    Parameters
    ----------
    x, ref : Tensor
        Same shape.

    Returns
    -------
    float
        Relative error.

    Examples
    --------
    >>> import torch
    >>> relative_error(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]))
    0.0
    """
    x64, r64 = x.double(), ref.double()
    return float((x64 - r64).norm() / r64.norm())


def sequential_sum(x: Tensor, acc_dtype: torch.dtype) -> Tensor:
    """Sum ``x`` along dim 0, one row at a time, in an ``acc_dtype`` accumulator.

    After every addition the running total is rounded to ``acc_dtype``. This is
    what a kernel with a low-precision accumulator does, and why mixed-precision
    training keeps bf16 inputs but fp32 accumulators (Micikevicius et al., "Mixed
    Precision Training", arXiv:1710.03740).

    Parameters
    ----------
    x : Tensor
        Shape ``(n, ...)``.
    acc_dtype : torch.dtype
        Accumulator dtype.

    Returns
    -------
    Tensor
        Shape ``x.shape[1:]``, dtype ``acc_dtype``.

    Examples
    --------
    >>> import torch
    >>> x = torch.full((1000,), 0.01, dtype=torch.bfloat16)
    >>> float(sequential_sum(x, torch.bfloat16)) < 5.0  # true sum is about 10
    True
    """
    raise NotImplementedError(
        "TODO: add the rows of x one by one into an accumulator of acc_dtype, rounding to "
        "acc_dtype after every addition"
    )


def accumulation_errors(n: int = 4096, k: int = 64, seed: int = 0) -> dict[str, float]:
    """Relative error of summing ``n`` small bf16 numbers with each accumulator.

    Draw ``x`` of shape ``(n, k)`` uniform in ``[0, 0.01)``, rounded to bf16. The
    reference is the float64 sum of the same bf16 values.

    Parameters
    ----------
    n : int
        Number of terms per sum.
    k : int
        Number of independent sums.
    seed : int
        Random seed.

    Returns
    -------
    dict of str to float
        ``{"bf16": err, "fp32": err}``.

    Examples
    --------
    >>> e = accumulation_errors(n=2048, k=8)
    >>> e["bf16"] > 100 * e["fp32"]
    True
    """
    raise NotImplementedError(
        "TODO: draw x (n, k) uniform in [0, 0.01) as bf16, sum it with a bf16 and an fp32 "
        "accumulator, return relative errors against the float64 sum"
    )


def matmul_with_accumulator(a: Tensor, b: Tensor, acc_dtype: torch.dtype) -> Tensor:
    """Matrix product ``a @ b`` built from rank-1 updates in an ``acc_dtype`` accumulator.

    The product of two bf16 numbers fits exactly in fp32, so each update
    ``a[:, i] * b[i, :]`` is formed in fp32; the running total is rounded to
    ``acc_dtype`` after every update. Tensor cores take bf16 inputs and
    accumulate in fp32 (the fp32 case here).

    Parameters
    ----------
    a : Tensor
        Shape ``(m, k)``.
    b : Tensor
        Shape ``(k, n)``.
    acc_dtype : torch.dtype
        Accumulator dtype.

    Returns
    -------
    Tensor
        Shape ``(m, n)``, dtype ``acc_dtype``.

    Examples
    --------
    >>> import torch
    >>> a, b = torch.ones(2, 3), torch.ones(3, 2)
    >>> matmul_with_accumulator(a, b, torch.float32).tolist()
    [[3.0, 3.0], [3.0, 3.0]]
    """
    raise NotImplementedError(
        "TODO: build a @ b from k rank-1 updates formed in fp32, accumulated with sequential_sum "
        "in acc_dtype"
    )


def matmul_errors(m: int = 32, k: int = 2048, n: int = 32, seed: int = 0) -> dict[str, float]:
    """Relative error of a bf16-input matmul with a bf16 vs an fp32 accumulator.

    ``a`` and ``b`` are standard normal, rounded to bf16. The reference is the
    float64 product of the same bf16 values.

    Parameters
    ----------
    m, k, n : int
        Shapes ``(m, k) @ (k, n)``.
    seed : int
        Random seed.

    Returns
    -------
    dict of str to float
        ``{"bf16": err, "fp32": err}``.

    Examples
    --------
    >>> e = matmul_errors(m=8, k=512, n=8)
    >>> e["bf16"] > 100 * e["fp32"]
    True
    """
    raise NotImplementedError(
        "TODO: draw bf16 a, b, multiply with a bf16 and an fp32 accumulator, return relative "
        "errors against the float64 product"
    )


def cast_values(value: float) -> dict[str, float]:
    """Round ``value`` to fp16, bf16 and fp32, and return what each dtype stores.

    fp16 has 5 exponent bits (largest finite value 65504); bf16 has fp32's 8
    exponent bits (largest about 3.4e38) but only 8 significand bits. So a large
    value overflows to ``inf`` in fp16 and survives, slightly rounded, in bf16.
    See https://pytorch.org/docs/stable/type_info.html (``torch.finfo``).

    Parameters
    ----------
    value : float
        Number to cast.

    Returns
    -------
    dict of str to float
        Keys ``"float16"``, ``"bfloat16"``, ``"float32"``.

    Examples
    --------
    >>> cast_values(70000.0)["float16"]
    inf
    >>> cast_values(70000.0)["bfloat16"]
    70144.0
    """
    raise NotImplementedError(
        "TODO: round value to float16, bfloat16 and float32 and return each stored value as a "
        "Python float"
    )


# =============================================================== part 5: profiling


class Block(nn.Module):
    """One pre-norm transformer block: causal attention, then a GELU MLP (provided).

    Parameters
    ----------
    d_model : int
        Width.
    n_heads : int
        Attention heads.
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.up = nn.Linear(d_model, 4 * d_model, bias=False)
        self.down = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Map ``(B, T, d_model)`` to ``(B, T, d_model)``."""
        bsz, t, dm = x.shape
        qkv = self.qkv(self.ln1(x)).view(bsz, t, 3, self.n_heads, dm // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(bsz, t, dm))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class TinyLM(nn.Module):
    """A tiny pre-norm causal transformer for profiling (provided).

    Attention uses ``F.scaled_dot_product_attention`` with ``is_causal=True``.
    All linear layers have no bias.

    Parameters
    ----------
    vocab : int
        Vocabulary size.
    d_model : int
        Width.
    n_layers : int
        Number of blocks.
    n_heads : int
        Attention heads.
    seq_len : int
        Maximum sequence length.
    """

    def __init__(
        self,
        vocab: int = 64,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        seq_len: int = 64,
    ) -> None:
        super().__init__()
        self.n_layers, self.d_model, self.n_heads = n_layers, d_model, n_heads
        self.emb = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.blocks = nn.Sequential(*(Block(d_model, n_heads) for _ in range(n_layers)))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx: Tensor, targets: Tensor) -> Tensor:
        """Return the mean cross-entropy loss for ``idx`` (``(B, T)``) and ``targets``."""
        t = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(t, device=idx.device))
        logits = self.head(self.ln_f(self.blocks(x)))
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


class TokenBatches(Dataset):
    """Pre-made random token batches; item ``i`` is one whole batch (provided).

    Parameters
    ----------
    n_batches : int
        Number of batches.
    batch_size, seq_len, vocab : int
        Batch shape and vocabulary size.
    stall_s : float
        Seconds to sleep in every ``__getitem__``: a planted data-loader stall
        (think slow disk, slow tokenizer, or a remote bucket).
    seed : int
        Random seed.
    """

    def __init__(
        self,
        n_batches: int,
        batch_size: int = 16,
        seq_len: int = 64,
        vocab: int = 64,
        stall_s: float = 0.0,
        seed: int = 0,
    ) -> None:
        g = torch.Generator().manual_seed(seed)
        self.tokens = torch.randint(0, vocab, (n_batches, batch_size, seq_len + 1), generator=g)
        self.stall_s = stall_s

    def __len__(self) -> int:
        """Return the number of batches."""
        return self.tokens.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Return ``(inputs, targets)`` for batch ``index``, after the planted stall."""
        if self.stall_s > 0:
            time.sleep(self.stall_s)
        seq = self.tokens[index]
        return seq[:, :-1], seq[:, 1:]


def make_loader(dataset: TokenBatches) -> DataLoader:
    """Return a single-process loader that yields one pre-made batch per step (provided).

    ``batch_size=None`` turns off automatic batching, and ``num_workers=0`` runs
    ``__getitem__`` in the training process, so a stall there blocks the step.

    Parameters
    ----------
    dataset : TokenBatches
        The dataset.

    Returns
    -------
    DataLoader
        The loader.
    """
    return DataLoader(dataset, batch_size=None, shuffle=False, num_workers=0)


def profile_training(
    model: nn.Module, loader: Iterable, optimizer: torch.optim.Optimizer, n_steps: int
) -> profile:
    """Profile ``n_steps`` training steps with labelled regions.

    Each step has four regions, recorded with ``torch.profiler.record_function``:
    ``"data"`` (get the next batch), ``"forward"`` (the loss), ``"backward"``
    and ``"optimizer"`` (step and zero grad). Profiles CPU activity only. Docs:
    https://pytorch.org/docs/stable/profiler.html

    Parameters
    ----------
    model : nn.Module
        Called as ``model(inputs, targets)``, returns a scalar loss.
    loader : Iterable
        Yields ``(inputs, targets)``; must have at least ``n_steps`` items.
    optimizer : torch.optim.Optimizer
        Optimizer over the model's parameters.
    n_steps : int
        Number of steps to profile.

    Returns
    -------
    torch.profiler.profile
        The finished profiler; call ``.key_averages()`` on it.
    """
    raise NotImplementedError(
        "TODO: run n_steps training steps inside torch.profiler.profile (CPU), wrapping data, "
        "forward, backward and optimizer in record_function regions with those names; return the "
        "profiler"
    )


def time_fractions(prof: profile, labels: tuple[str, ...] = LABELS) -> dict[str, float]:
    """Fraction of the labelled step time spent in each label.

    Uses each label's *total* CPU time from ``prof.key_averages()`` (time inside
    the region, children included), summed over all steps. The fractions sum to 1.

    Parameters
    ----------
    prof : torch.profiler.profile
        A finished profiler.
    labels : tuple of str
        Region names to read.

    Returns
    -------
    dict of str to float
        ``{label: fraction}``.

    Examples
    --------
    >>> import time
    >>> from torch.profiler import profile, record_function
    >>> with profile() as p:
    ...     with record_function("a"):
    ...         time.sleep(0.03)
    ...     with record_function("b"):
    ...         time.sleep(0.01)
    >>> f = time_fractions(p, ("a", "b"))
    >>> 0.6 < f["a"] < 0.9
    True
    """
    raise NotImplementedError(
        "TODO: read prof.key_averages(), take each label's total CPU time (children included), "
        "return fractions that sum to 1"
    )


def bottleneck(fractions: dict[str, float]) -> str:
    """Return the label with the largest time fraction.

    Parameters
    ----------
    fractions : dict of str to float
        Output of :func:`time_fractions`.

    Returns
    -------
    str
        The bottleneck label.

    Examples
    --------
    >>> bottleneck({"data": 0.7, "forward": 0.2, "backward": 0.1})
    'data'
    """
    raise NotImplementedError("TODO: return the label with the largest fraction")


# =============================================================== part 6: MFU


def matmul_params(model: nn.Module) -> int:
    """Count weights of all ``nn.Linear`` layers (provided).

    Convention: :math:`N` in :math:`6N` counts weights that take part in a
    matmul. Embedding lookups and norms are left out.

    Parameters
    ----------
    model : nn.Module
        The model.

    Returns
    -------
    int
        Number of matmul weights.

    Examples
    --------
    >>> matmul_params(TinyLM(vocab=64, d_model=128, n_layers=2))
    401408
    """
    return sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))


def train_flops_per_token(
    n_params: int, n_layers: int, d_attn: int, seq_len: int, causal: bool = True
) -> float:
    r"""Training FLOPs per token: weight matmuls plus attention matmuls.

    :math:`6N` covers forward (2N) and backward (4N) of the weight matmuls.
    Attention adds :math:`QK^\top` and :math:`PV`: :math:`12 L d_{attn} s` per
    token if all :math:`s \times s` scores are counted (PaLM, arXiv:2204.02311,
    Appendix B). With ``causal=True`` only the visible half is counted, which is
    the work causal FlashAttention does.

    Parameters
    ----------
    n_params : int
        Matmul weights :math:`N`.
    n_layers : int
        Layers :math:`L`.
    d_attn : int
        Heads times head dimension.
    seq_len : int
        Sequence length :math:`s`.
    causal : bool
        Count only the causal half of the attention matrix.

    Returns
    -------
    float
        FLOPs per token.

    Examples
    --------
    >>> train_flops_per_token(1000, 2, 8, 10, causal=False)
    7920.0
    >>> train_flops_per_token(1000, 2, 8, 10, causal=True)
    6960.0
    """
    raise NotImplementedError(
        "TODO: return weight-matmul FLOPs (forward + backward) plus attention-matmul FLOPs per "
        "token; count half of the attention matrix when causal"
    )


def mfu(tokens_per_s: float, flops_per_token: float, peak_flops: float) -> float:
    """Model FLOPs utilization: achieved model FLOP/s divided by peak FLOP/s.

    Parameters
    ----------
    tokens_per_s : float
        Measured training throughput.
    flops_per_token : float
        Model FLOPs per token (no recomputation counted).
    peak_flops : float
        Peak FLOP/s of the hardware.

    Returns
    -------
    float
        MFU, a number in ``(0, 1]`` for a sane measurement.

    Examples
    --------
    >>> mfu(1000.0, 6e9, 1.5e13)
    0.4
    """
    raise NotImplementedError("TODO: return achieved model FLOP/s divided by peak FLOP/s")


def measure_peak_flops(size: int = 1024, repeats: int = 5) -> float:
    """Measure the peak fp32 matmul FLOP/s of this machine.

    Open-ended: pick the matrix size, warmup and timing method. A square matmul
    of size ``n`` costs ``2 n^3`` FLOPs. The result must be at least what a
    plain matmul on this machine reaches, or MFU can come out above 1.

    Parameters
    ----------
    size : int
        Matrix size.
    repeats : int
        Timed runs.

    Returns
    -------
    float
        Peak FLOP/s.
    """
    raise NotImplementedError(
        "TODO: time a large fp32 matmul (your choice of warmup and repeats) and return the best "
        "FLOP/s"
    )


def measure_step_mfu(
    model: TinyLM,
    optimizer: torch.optim.Optimizer,
    inputs: Tensor,
    targets: Tensor,
    peak_flops: float,
    n_steps: int = 5,
) -> dict[str, float]:
    """Time full training steps of ``model`` and report MFU.

    Open-ended: choose warmup and timing. FLOPs per token use
    :func:`matmul_params` and :func:`train_flops_per_token`; pick the causal or
    the full-matrix convention and say which in a comment.

    Parameters
    ----------
    model : TinyLM
        The model.
    optimizer : torch.optim.Optimizer
        Its optimizer.
    inputs, targets : Tensor
        One batch, shape ``(B, T)``.
    peak_flops : float
        Peak FLOP/s, e.g. from :func:`measure_peak_flops`.
    n_steps : int
        Timed steps.

    Returns
    -------
    dict of str to float
        Keys ``"tokens_per_s"``, ``"flops_per_token"``, ``"mfu"``.
    """
    raise NotImplementedError(
        "TODO: time full training steps, compute tokens/s and FLOPs per token (state your "
        "convention), return tokens_per_s, flops_per_token and mfu"
    )
