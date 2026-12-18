"""L03 exercise: scaled dot-product attention, multi-head / grouped-query attention, RoPE.

Fill in every function that raises ``NotImplementedError``. Shapes follow the PyTorch
convention ``(batch, heads, seq, head_dim)``. Do not call
``torch.nn.functional.scaled_dot_product_attention`` in your code: the tests use it as
the reference.

References
----------
- Vaswani et al. 2017, "Attention Is All You Need", arXiv:1706.03762.
- Shazeer 2019, "Fast Transformer Decoding: One Write-Head is All You Need" (MQA),
  arXiv:1911.02150.
- Ainslie et al. 2023, "GQA: Training Generalized Multi-Query Transformer Models",
  arXiv:2305.13245.
- Su et al. 2021, "RoFormer: Enhanced Transformer with Rotary Position Embedding",
  arXiv:2104.09864.
"""

import math  # noqa: F401  (you will need math.sqrt)

import torch
from torch import Tensor, nn


def causal_mask(seq_len: int, device: torch.device | None = None) -> Tensor:
    """Build a boolean causal mask where ``True`` means "may attend".

    Query position ``i`` may attend to key positions ``j <= i``.

    Hints
    -----
    One call on a tensor of ones gives you a lower triangle. Keep ``dtype=torch.bool``.

    Parameters
    ----------
    seq_len : int
        Number of query (and key) positions.
    device : torch.device or None
        Device of the returned tensor.

    Returns
    -------
    Tensor
        Bool tensor of shape ``(seq_len, seq_len)``, lower-triangular.
    """
    raise NotImplementedError("TODO: lower-triangular bool matrix of ones (see Tensor.tril)")


def scaled_dot_product_attention(
    q: Tensor, k: Tensor, v: Tensor, causal: bool = False, mask: Tensor | None = None
) -> Tensor:
    r"""Compute :math:`\mathrm{softmax}(QK^\top / \sqrt{d_k} + M)\,V` (Vaswani et al. 2017, Eq. 1).

    Hints
    -----
    1. Scores: multiply ``q`` by ``k`` with its last two dims swapped; divide by
       ``sqrt(d_k)`` where ``d_k = q.size(-1)``.
    2. Masking: where a position is *not* allowed, set the score to ``-inf``
       (``Tensor.masked_fill`` with the negated bool mask). Apply the causal mask and
       the optional ``mask``.
    3. Softmax over the key axis (the last one), then multiply by ``v``.
    ``torch.softmax`` already subtracts the max, so large scores stay finite.

    Parameters
    ----------
    q : Tensor
        Queries, shape ``(..., T_q, d_k)``.
    k : Tensor
        Keys, shape ``(..., T_k, d_k)``.
    v : Tensor
        Values, shape ``(..., T_k, d_v)``.
    causal : bool
        If True, apply a causal mask (requires ``T_q == T_k``).
    mask : Tensor or None
        Optional bool mask broadcastable to ``(..., T_q, T_k)``; ``True`` means "may attend".

    Returns
    -------
    Tensor
        Output of shape ``(..., T_q, d_v)``.
    """
    raise NotImplementedError("TODO: scores = q @ k^T / sqrt(d_k); mask with -inf; softmax; @ v")


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """Repeat each key/value head ``n_rep`` times so GQA can reuse plain attention.

    Head ``h`` of the output uses KV head ``h // n_rep`` (Ainslie et al. 2023).

    Hints
    -----
    The order matters: KV head 0 must be copied into output heads ``0..n_rep-1``, not
    spread out as ``0, H_kv, 2*H_kv, ...``. Insert a new axis after the head axis,
    ``expand`` it to ``n_rep``, then ``reshape``. (``repeat_interleave`` also works but
    copies memory.)

    Parameters
    ----------
    x : Tensor
        Shape ``(B, H_kv, T, d)``.
    n_rep : int
        Query heads per KV head, ``H / H_kv``.

    Returns
    -------
    Tensor
        Shape ``(B, H_kv * n_rep, T, d)``.
    """
    raise NotImplementedError(
        "TODO: x[:, :, None] -> expand n_rep -> reshape (B, H_kv*n_rep, T, d)"
    )


def rope_cos_sin(
    seq_len: int, head_dim: int, base: float = 10000.0, device: torch.device | None = None
) -> tuple[Tensor, Tensor]:
    r"""Precompute RoPE angles :math:`m\,\theta_i` (Su et al. 2021).

    Frequencies are :math:`\theta_i = b^{-2i/d}` for :math:`i = 0 .. d/2 - 1`.

    Hints
    -----
    ``i`` runs over ``0 .. d/2 - 1``; ``torch.arange(0, d, 2) / d`` gives ``2i/d``.
    The angle table is the outer product of positions ``m`` and frequencies ``theta``.
    Return float32 tensors.

    Parameters
    ----------
    seq_len : int
        Number of positions ``m = 0 .. seq_len-1``.
    head_dim : int
        Head dimension ``d`` (must be even).
    base : float
        RoPE base ``b`` (10000 in RoFormer; Llama 3 uses 500000).
    device : torch.device or None
        Device of the returned tensors.

    Returns
    -------
    tuple of Tensor
        ``(cos, sin)``, each of shape ``(seq_len, head_dim // 2)``, float32.
    """
    raise NotImplementedError("TODO: theta = base**(-arange(0,d,2)/d); angles = outer(m, theta)")


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate pairs of features by position-dependent angles (RoPE).

    Uses the "half-split" pairing of GPT-NeoX / Llama: feature ``i`` pairs with
    feature ``i + d/2``. Each pair ``(x1, x2)`` becomes
    ``(x1 cos - x2 sin, x1 sin + x2 cos)``. Lesson M08's snippet uses the RoFormer
    pairing ``(x[2i], x[2i+1])`` instead; the tests here expect half-split.

    Hints
    -----
    Split the last dim into two halves with ``chunk(2, dim=-1)``. ``cos``/``sin`` of
    shape ``(T, d/2)`` broadcast against ``(..., T, d/2)``. Concatenate the two rotated
    halves. Do the math in float32 and cast back to ``x.dtype``.

    Parameters
    ----------
    x : Tensor
        Shape ``(..., T, d)``.
    cos : Tensor
        Shape ``(T, d/2)`` from :func:`rope_cos_sin`.
    sin : Tensor
        Shape ``(T, d/2)`` from :func:`rope_cos_sin`.

    Returns
    -------
    Tensor
        Rotated tensor, same shape and dtype as ``x``.
    """
    raise NotImplementedError("TODO: x1, x2 = halves; cat([x1*cos - x2*sin, x1*sin + x2*cos])")


class MultiHeadAttention(nn.Module):
    """Causal self-attention with optional grouped-query heads and RoPE.

    ``n_kv_heads == n_heads`` gives standard MHA, ``n_kv_heads == 1`` gives MQA,
    anything in between gives GQA. No biases (as in Llama-style models).

    Parameters
    ----------
    d_model : int
        Model width.
    n_heads : int
        Number of query heads; must divide ``d_model``.
    n_kv_heads : int or None
        Number of key/value heads; must divide ``n_heads``. Defaults to ``n_heads``.
    rope : bool
        Apply RoPE to queries and keys.
    rope_base : float
        RoPE base.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        rope: bool = True,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        n_kv_heads = n_kv_heads or n_heads
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.rope, self.rope_base = rope, rope_base
        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: Tensor, causal: bool = True) -> Tensor:
        """Apply attention.

        Hints
        -----
        1. Project with ``wq``, ``wk``, ``wv``; ``view`` to ``(B, T, heads, head_dim)`` and
           ``transpose(1, 2)`` to ``(B, heads, T, head_dim)``. K and V use ``n_kv_heads``.
        2. If ``self.rope``: build cos/sin for length ``T`` and rotate q and k (not v).
        3. Expand K and V with :func:`repeat_kv` so every query head has a KV head.
        4. Call your :func:`scaled_dot_product_attention`.
        5. Transpose back, merge heads to ``(B, T, n_heads * head_dim)``, apply ``wo``.

        Parameters
        ----------
        x : Tensor
            Input of shape ``(B, T, d_model)``.
        causal : bool
            Use a causal mask.

        Returns
        -------
        Tensor
            Output of shape ``(B, T, d_model)``.
        """
        raise NotImplementedError(
            "TODO: project -> split heads -> RoPE(q,k) -> repeat_kv -> attn -> wo"
        )
