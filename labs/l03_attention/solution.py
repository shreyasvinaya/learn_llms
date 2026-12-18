"""L03 reference: scaled dot-product attention, multi-head / grouped-query attention, RoPE.

Shapes follow the PyTorch convention ``(batch, heads, seq, head_dim)``.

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

import math

import torch
from torch import Tensor, nn


def causal_mask(seq_len: int, device: torch.device | None = None) -> Tensor:
    """Build a boolean causal mask where ``True`` means "may attend".

    Query position ``i`` may attend to key positions ``j <= i``.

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

    Examples
    --------
    >>> causal_mask(3).int().tolist()
    [[1, 0, 0], [1, 1, 0], [1, 1, 1]]
    """
    return torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()


def scaled_dot_product_attention(
    q: Tensor, k: Tensor, v: Tensor, causal: bool = False, mask: Tensor | None = None
) -> Tensor:
    r"""Compute :math:`\mathrm{softmax}(QK^\top / \sqrt{d_k} + M)\,V` (Vaswani et al. 2017, Eq. 1).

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

    Examples
    --------
    >>> q = k = v = torch.ones(1, 2, 4)
    >>> scaled_dot_product_attention(q, k, v, causal=True).shape
    torch.Size([1, 2, 4])
    """
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if causal:
        scores = scores.masked_fill(~causal_mask(q.size(-2), q.device), float("-inf"))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """Repeat each key/value head ``n_rep`` times so GQA can reuse plain attention.

    Head ``h`` of the output uses KV head ``h // n_rep`` (Ainslie et al. 2023).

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

    Examples
    --------
    >>> repeat_kv(torch.arange(2.0).view(1, 2, 1, 1), 2).flatten().tolist()
    [0.0, 0.0, 1.0, 1.0]
    """
    b, h_kv, t, d = x.shape
    return x[:, :, None].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


def rope_cos_sin(
    seq_len: int, head_dim: int, base: float = 10000.0, device: torch.device | None = None
) -> tuple[Tensor, Tensor]:
    r"""Precompute RoPE angles :math:`m\,\theta_i` (Su et al. 2021).

    Frequencies are :math:`\theta_i = b^{-2i/d}` for :math:`i = 0 .. d/2 - 1`.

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

    Examples
    --------
    >>> cos, sin = rope_cos_sin(4, 8)
    >>> cos.shape, float(cos[0, 0]), float(sin[0, 0])
    (torch.Size([4, 4]), 1.0, 0.0)
    """
    inv_freq = base ** (-torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    angles = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate pairs of features by position-dependent angles (RoPE).

    Uses the "half-split" pairing of GPT-NeoX / Llama: feature ``i`` pairs with
    feature ``i + d/2``. Each pair ``(x1, x2)`` becomes
    ``(x1 cos - x2 sin, x1 sin + x2 cos)``.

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

    Examples
    --------
    >>> x = torch.randn(1, 3, 8)
    >>> cos, sin = rope_cos_sin(3, 8)
    >>> torch.allclose(apply_rope(x, cos, sin)[:, 0], x[:, 0])
    True
    """
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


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

    Examples
    --------
    >>> attn = MultiHeadAttention(32, n_heads=4, n_kv_heads=2)
    >>> attn(torch.randn(2, 5, 32)).shape
    torch.Size([2, 5, 32])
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
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.rope:
            cos, sin = rope_cos_sin(t, self.head_dim, self.rope_base, x.device)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        n_rep = self.n_heads // self.n_kv_heads
        y = scaled_dot_product_attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep), causal)
        return self.wo(y.transpose(1, 2).reshape(b, t, -1))
