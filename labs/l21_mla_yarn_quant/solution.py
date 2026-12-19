"""L21 solution: multi-head latent attention, YaRN RoPE scaling and weight quantization.

Three independent parts:

1. **MLA** (multi-head latent attention). Each token is compressed to one small latent
   ``c_kv`` plus one RoPE key ``k_rope`` shared by all heads. Only these two are cached.
   Decode runs in two ways: *naive* (rebuild per-head K and V from the latent) and
   *absorbed* (fold the key up-projection into the query side and the value
   up-projection into the output projection, then attend directly over the latents).
2. **YaRN** RoPE scaling, with position interpolation (PI) and NTK-aware base scaling
   for comparison.
3. **Group-wise quantization**: symmetric absmax INT8/INT4, asymmetric (zero-point)
   quantization, INT4 packing, and the loss change on a small trained model.

RoPE pairing convention: interleaved pairs ``(x[2i], x[2i+1])`` (RoFormer), as in the
code of lesson M08.

References
----------
- DeepSeek-AI 2024, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts
  Language Model", arXiv:2405.04434 (MLA, decoupled RoPE, weight absorption).
- Su et al. 2021, "RoFormer: Enhanced Transformer with Rotary Position Embedding",
  arXiv:2104.09864 (RoPE).
- Shazeer 2019, "Fast Transformer Decoding: One Write-Head is All You Need",
  arXiv:1911.02150 (MQA).
- Ainslie et al. 2023, "GQA: Training Generalized Multi-Query Transformer Models from
  Multi-Head Checkpoints", arXiv:2305.13245 (GQA).
- Peng et al. 2023, "YaRN: Efficient Context Window Extension of Large Language Models",
  arXiv:2309.00071 (NTK-aware, NTK-by-parts, YaRN).
- Chen et al. 2023, "Extending Context Window of Large Language Models via Positional
  Interpolation", arXiv:2306.15595 (PI).
- Jacob et al. 2018, "Quantization and Training of Neural Networks for Efficient
  Integer-Arithmetic-Only Inference", arXiv:1712.05877 (affine / zero-point quantization).
- Dettmers et al. 2022, "LLM.int8(): 8-bit Matrix Multiplication for Transformers at
  Scale", arXiv:2208.07339 (absmax quantization).
"""

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

# =====================================================================================
# Part 1 · Multi-head latent attention (MLA)
# =====================================================================================

# ---------------------------------------------------------------- given helpers


def rope_inv_freq(d_rot: int, base: float = 10_000.0) -> Tensor:
    """
    Plain RoPE frequencies ``theta_i = base^(-2i/d_rot)`` in float64.

    Source: Su et al. 2021, "RoFormer", arXiv:2104.09864.

    Parameters
    ----------
    d_rot : int
        Number of rotated dimensions (even).
    base : float
        RoPE base ``b``.

    Returns
    -------
    Tensor
        Shape ``(d_rot // 2,)``, float64. Index 0 is the fastest pair.

    Examples
    --------
    >>> rope_inv_freq(4, 100.0).tolist()
    [1.0, 0.1]
    """
    if d_rot % 2:
        raise ValueError(f"d_rot must be even, got {d_rot}")
    return base ** (-torch.arange(0, d_rot, 2, dtype=torch.float64) / d_rot)


def rope_tables(pos: Tensor, inv_freq: Tensor) -> tuple[Tensor, Tensor]:
    """
    Cos and sin tables for positions ``pos`` (angles computed in float64).

    Parameters
    ----------
    pos : Tensor
        Integer positions, shape ``(T,)``.
    inv_freq : Tensor
        Frequencies, shape ``(d_rot // 2,)``.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(cos, sin)``, each of shape ``(T, d_rot // 2)``, float64.
    """
    ang = pos.to(torch.float64)[:, None] * inv_freq.to(torch.float64)[None, :]
    return ang.cos(), ang.sin()


def apply_rope_tables(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """
    Rotate interleaved pairs ``(x[..., 2i], x[..., 2i+1])`` with given cos/sin tables.

    Parameters
    ----------
    x : Tensor
        Shape ``(..., T, d_rot)``.
    cos, sin : Tensor
        Shape ``(T, d_rot // 2)``. They may carry an extra scale (YaRN).

    Returns
    -------
    Tensor
        Same shape and dtype as ``x``.
    """
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


def apply_rope(x: Tensor, pos: Tensor, inv_freq: Tensor) -> Tensor:
    """
    Plain RoPE on interleaved pairs (the M08 convention).

    Parameters
    ----------
    x : Tensor
        Shape ``(..., T, d_rot)``.
    pos : Tensor
        Integer positions, shape ``(T,)``.
    inv_freq : Tensor
        Frequencies, shape ``(d_rot // 2,)``.

    Returns
    -------
    Tensor
        Rotated ``x``.

    Examples
    --------
    >>> x = torch.tensor([[1.0, 0.0]])
    >>> apply_rope(x, torch.tensor([0]), rope_inv_freq(2)).tolist()
    [[1.0, 0.0]]
    """
    cos, sin = rope_tables(pos, inv_freq)
    return apply_rope_tables(x, cos, sin)


@dataclass
class MLAConfig:
    """
    Sizes of one MLA layer.

    Attributes
    ----------
    d_model : int
        Hidden size ``d``.
    n_heads : int
        Number of query heads ``n_h``.
    d_head : int
        Per-head size of the position-free ("nope") query/key part and of the value.
    d_rope : int
        Size of the decoupled RoPE query/key part ``d_h^R`` (even).
    d_c : int
        KV latent size ``d_c``.
    rope_base : float
        RoPE base.
    """

    d_model: int = 64
    n_heads: int = 4
    d_head: int = 16
    d_rope: int = 8
    d_c: int = 24
    rope_base: float = 10_000.0


@dataclass
class MLAParams:
    """
    Weights of one MLA layer (no biases, no query compression).

    DeepSeek-V2/V3 also compress the query through a latent ``c_Q``. That saves
    activation memory in training but does not change the KV cache, so it is left out.

    Attributes
    ----------
    w_q : Tensor
        Content query, ``(n_heads * d_head, d_model)``.
    w_qr : Tensor
        RoPE query, ``(n_heads * d_rope, d_model)``.
    w_dkv : Tensor
        KV down-projection ``W^{DKV}``, ``(d_c, d_model)``.
    w_kr : Tensor
        Shared RoPE key projection ``W^{KR}``, ``(d_rope, d_model)``.
    w_uk : Tensor
        Key up-projection per head ``W^{UK}_i``, ``(n_heads, d_head, d_c)``.
    w_uv : Tensor
        Value up-projection per head ``W^{UV}_i``, ``(n_heads, d_head, d_c)``.
    w_o : Tensor
        Output projection, ``(d_model, n_heads * d_head)``.
    """

    w_q: Tensor
    w_qr: Tensor
    w_dkv: Tensor
    w_kr: Tensor
    w_uk: Tensor
    w_uv: Tensor
    w_o: Tensor


def init_mla_params(cfg: MLAConfig, seed: int = 0, dtype: torch.dtype = torch.float64) -> MLAParams:
    """
    Random MLA weights with ``1/sqrt(fan_in)`` scale.

    Parameters
    ----------
    cfg : MLAConfig
        Layer sizes.
    seed : int
        Seed for the generator.
    dtype : torch.dtype
        Weight dtype (float64 makes equivalence tests tight).

    Returns
    -------
    MLAParams
        The weights.
    """
    g = torch.Generator().manual_seed(seed)
    h, dh, dr, dc, d = cfg.n_heads, cfg.d_head, cfg.d_rope, cfg.d_c, cfg.d_model

    def rnd(*shape: int, fan_in: int) -> Tensor:
        return torch.randn(*shape, generator=g, dtype=dtype) / math.sqrt(fan_in)

    return MLAParams(
        w_q=rnd(h * dh, d, fan_in=d),
        w_qr=rnd(h * dr, d, fan_in=d),
        w_dkv=rnd(dc, d, fan_in=d),
        w_kr=rnd(dr, d, fan_in=d),
        w_uk=rnd(h, dh, dc, fan_in=dc),
        w_uv=rnd(h, dh, dc, fan_in=dc),
        w_o=rnd(d, h * dh, fan_in=h * dh),
    )


@dataclass
class AbsorbedMLA:
    """
    MLA weights for absorbed decode. ``W^{UK}`` and ``W^{UV}`` appear only folded in.

    Attributes
    ----------
    w_q_lat : Tensor
        Query-to-latent map per head, ``(n_heads, d_c, d_model)``.
    w_qr : Tensor
        RoPE query, ``(n_heads * d_rope, d_model)`` (unchanged).
    w_dkv : Tensor
        KV down-projection, ``(d_c, d_model)`` (unchanged).
    w_kr : Tensor
        Shared RoPE key projection, ``(d_rope, d_model)`` (unchanged).
    w_o_lat : Tensor
        Latent-to-output map, ``(d_model, n_heads, d_c)``.
    """

    w_q_lat: Tensor
    w_qr: Tensor
    w_dkv: Tensor
    w_kr: Tensor
    w_o_lat: Tensor


def causal_mask(pos: Tensor, n_keys: int) -> Tensor:
    """
    Boolean mask: query at position ``pos[t]`` may see cache slots ``0..pos[t]``.

    Cache slot ``j`` holds the token at position ``j``.

    Parameters
    ----------
    pos : Tensor
        Query positions, shape ``(T,)``.
    n_keys : int
        Number of cached tokens.

    Returns
    -------
    Tensor
        Shape ``(T, n_keys)``, ``True`` where attention is allowed.
    """
    return torch.arange(n_keys)[None, :] <= pos[:, None]


# ---------------------------------------------------------------- core


def mla_compress(p: MLAParams, cfg: MLAConfig, h: Tensor, pos: Tensor) -> tuple[Tensor, Tensor]:
    """
    Compute what MLA caches for each token: the KV latent and the shared RoPE key.

    ``c_kv = W^{DKV} h`` (no position) and ``k_rope = RoPE(W^{KR} h)`` (one per token, shared
    by all heads). Source: DeepSeek-V2, arXiv:2405.04434, Sec. 2.1.

    Parameters
    ----------
    p : MLAParams
        Weights.
    cfg : MLAConfig
        Sizes.
    h : Tensor
        Hidden states, ``(T, d_model)``.
    pos : Tensor
        Positions of these tokens, ``(T,)``.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``c_kv`` of shape ``(T, d_c)`` and ``k_rope`` of shape ``(T, d_rope)``.
    """
    c_kv = h @ p.w_dkv.T
    k_rope = apply_rope(h @ p.w_kr.T, pos, rope_inv_freq(cfg.d_rope, cfg.rope_base))
    return c_kv, k_rope


def mla_attention_naive(
    p: MLAParams, cfg: MLAConfig, h: Tensor, pos: Tensor, c_kv: Tensor, k_rope: Tensor
) -> Tensor:
    """
    MLA output for queries ``h`` by materialising per-head keys and values.

    For each head ``i``: ``k_i = [W^{UK}_i c ; k_rope]``, ``v_i = W^{UV}_i c``,
    ``q_i = [q^C_i ; RoPE(q^R_i)]``, causal softmax with scale ``1/sqrt(d_head + d_rope)``,
    then the output projection over the concatenated heads.

    Parameters
    ----------
    p : MLAParams
        Weights.
    cfg : MLAConfig
        Sizes.
    h : Tensor
        Query hidden states, ``(T, d_model)``.
    pos : Tensor
        Query positions, ``(T,)``; each must be ``< len(c_kv)``.
    c_kv : Tensor
        Cached latents for positions ``0..S-1``, ``(S, d_c)``.
    k_rope : Tensor
        Cached RoPE keys for positions ``0..S-1``, ``(S, d_rope)``.

    Returns
    -------
    Tensor
        Attention output, ``(T, d_model)``.
    """
    nh, dh, dr = cfg.n_heads, cfg.d_head, cfg.d_rope
    t = h.shape[0]
    q_c = (h @ p.w_q.T).view(t, nh, dh).transpose(0, 1)  # (H, T, dh)
    q_r = (h @ p.w_qr.T).view(t, nh, dr).transpose(0, 1)  # (H, T, dr)
    q_r = apply_rope(q_r, pos, rope_inv_freq(dr, cfg.rope_base))
    k_c = torch.einsum("hdc,sc->hsd", p.w_uk, c_kv)  # (H, S, dh)
    v = torch.einsum("hdc,sc->hsd", p.w_uv, c_kv)  # (H, S, dh)
    scores = q_c @ k_c.transpose(-1, -2) + q_r @ k_rope.T  # (H, T, S)
    scores = scores / math.sqrt(dh + dr)
    scores = scores.masked_fill(~causal_mask(pos, c_kv.shape[0]), float("-inf"))
    o = scores.softmax(-1) @ v  # (H, T, dh)
    return o.transpose(0, 1).reshape(t, nh * dh) @ p.w_o.T


def absorb_weights(p: MLAParams, cfg: MLAConfig) -> AbsorbedMLA:
    """
    Fold ``W^{UK}`` into the query side and ``W^{UV}`` into the output projection.

    Logit identity: ``q_i^T (W^{UK}_i c) = ((W^{UK}_i)^T q_i)^T c``. Output identity:
    ``W^O_i (W^{UV}_i o_lat) = (W^O_i W^{UV}_i) o_lat``. Source: DeepSeek-V2,
    arXiv:2405.04434, Sec. 2.1.2.

    Parameters
    ----------
    p : MLAParams
        Weights.
    cfg : MLAConfig
        Sizes.

    Returns
    -------
    AbsorbedMLA
        Folded weights.
    """
    nh, dh, d = cfg.n_heads, cfg.d_head, cfg.d_model
    w_q = p.w_q.view(nh, dh, d)
    w_q_lat = torch.einsum("hdc,hdm->hcm", p.w_uk, w_q)  # (H, d_c, d_model)
    w_o = p.w_o.view(d, nh, dh)
    w_o_lat = torch.einsum("mhd,hdc->mhc", w_o, p.w_uv)  # (d_model, H, d_c)
    return AbsorbedMLA(w_q_lat=w_q_lat, w_qr=p.w_qr, w_dkv=p.w_dkv, w_kr=p.w_kr, w_o_lat=w_o_lat)


def mla_attention_absorbed(
    a: AbsorbedMLA, cfg: MLAConfig, h: Tensor, pos: Tensor, c_kv: Tensor, k_rope: Tensor
) -> Tensor:
    """
    MLA output computed directly over the cached latents (the "MQA mode" of MLA).

    Must equal :func:`mla_attention_naive` without building any per-head key or value.

    Parameters
    ----------
    a : AbsorbedMLA
        Folded weights.
    cfg : MLAConfig
        Sizes.
    h : Tensor
        Query hidden states, ``(T, d_model)``.
    pos : Tensor
        Query positions, ``(T,)``.
    c_kv : Tensor
        Cached latents, ``(S, d_c)``.
    k_rope : Tensor
        Cached RoPE keys, ``(S, d_rope)``.

    Returns
    -------
    Tensor
        Attention output, ``(T, d_model)``.
    """
    nh, dr = cfg.n_heads, cfg.d_rope
    t = h.shape[0]
    q_lat = torch.einsum("hcm,tm->htc", a.w_q_lat, h)  # (H, T, d_c)
    q_r = (h @ a.w_qr.T).view(t, nh, dr).transpose(0, 1)
    q_r = apply_rope(q_r, pos, rope_inv_freq(dr, cfg.rope_base))
    scores = q_lat @ c_kv.T + q_r @ k_rope.T  # (H, T, S)
    scores = scores / math.sqrt(cfg.d_head + dr)
    scores = scores.masked_fill(~causal_mask(pos, c_kv.shape[0]), float("-inf"))
    o_lat = scores.softmax(-1) @ c_kv  # (H, T, d_c)
    return torch.einsum("mhc,htc->tm", a.w_o_lat, o_lat)


def kv_cache_bytes_per_token(
    kind: str,
    n_layers: int,
    *,
    n_heads: int = 0,
    n_kv_heads: int = 0,
    d_head: int = 0,
    d_c: int = 0,
    d_rope: int = 0,
    bytes_per_el: int = 2,
) -> int:
    """
    KV-cache bytes per token (all layers, one sequence) for an attention variant.

    Formulas from lessons M09 and M18 (MHA/GQA/MQA: Shazeer 2019, arXiv:1911.02150;
    Ainslie et al. 2023, arXiv:2305.13245; MLA: DeepSeek-V2, arXiv:2405.04434).

    Parameters
    ----------
    kind : str
        ``"mha"``, ``"gqa"``, ``"mqa"`` or ``"mla"``.
    n_layers : int
        Number of layers ``L``.
    n_heads : int
        Query heads (used by ``"mha"``).
    n_kv_heads : int
        KV heads (used by ``"gqa"``).
    d_head : int
        Head size (used by MHA/GQA/MQA).
    d_c : int
        Latent size (used by ``"mla"``).
    d_rope : int
        Shared RoPE key size (used by ``"mla"``).
    bytes_per_el : int
        Bytes per cached number (2 for BF16, 1 for FP8).

    Returns
    -------
    int
        Bytes per token.

    Examples
    --------
    >>> kv_cache_bytes_per_token("mla", 61, d_c=512, d_rope=64)
    70272
    """
    if kind == "mha":
        return 2 * n_layers * n_heads * d_head * bytes_per_el
    if kind == "gqa":
        return 2 * n_layers * n_kv_heads * d_head * bytes_per_el
    if kind == "mqa":
        return 2 * n_layers * 1 * d_head * bytes_per_el
    if kind == "mla":
        return n_layers * (d_c + d_rope) * bytes_per_el
    raise ValueError(f"unknown attention kind {kind!r}")


# =====================================================================================
# Part 2 · RoPE context extension: PI, NTK-aware, YaRN
# =====================================================================================


def pi_inv_freq(d_rot: int, base: float, s: float) -> Tensor:
    """
    Position interpolation: every frequency divided by the scale factor ``s``.

    Source: Chen et al. 2023, "Extending Context Window of Large Language Models via
    Positional Interpolation", arXiv:2306.15595.

    Parameters
    ----------
    d_rot : int
        Rotated dimensions.
    base : float
        RoPE base.
    s : float
        Scale factor ``L' / L``.

    Returns
    -------
    Tensor
        Shape ``(d_rot // 2,)``, float64.
    """
    return rope_inv_freq(d_rot, base) / s


def ntk_aware_inv_freq(d_rot: int, base: float, s: float) -> Tensor:
    """
    NTK-aware scaling: plain RoPE with a larger base ``b' = b * s^(d/(d-2))``.

    The fastest pair is unchanged and the slowest pair is divided by exactly ``s``.
    Source: Peng et al. 2023, "YaRN", arXiv:2309.00071, Sec. 3.1 and Eq. 22.

    Parameters
    ----------
    d_rot : int
        Rotated dimensions ``|D|``.
    base : float
        RoPE base ``b``.
    s : float
        Scale factor.

    Returns
    -------
    Tensor
        Shape ``(d_rot // 2,)``, float64.
    """
    return rope_inv_freq(d_rot, base * s ** (d_rot / (d_rot - 2)))


def yarn_ramp(r: Tensor, alpha: float = 1.0, beta: float = 32.0) -> Tensor:
    """
    YaRN ramp ``gamma(r)``: 0 below ``alpha`` turns, 1 above ``beta`` turns, linear between.

    ``r`` is the number of full turns a RoPE pair makes in the original context.
    Hugging Face calls ``alpha`` ``beta_slow`` (default 1) and ``beta`` ``beta_fast``
    (default 32). Source: Peng et al. 2023, "YaRN", arXiv:2309.00071, Eq. 11.

    Parameters
    ----------
    r : Tensor
        Turns per pair.
    alpha : float
        Lower edge.
    beta : float
        Upper edge.

    Returns
    -------
    Tensor
        ``gamma`` in ``[0, 1]``, same shape as ``r``.
    """
    return ((r - alpha) / (beta - alpha)).clamp(0.0, 1.0)


def yarn_inv_freq(
    d_rot: int,
    base: float,
    s: float,
    original_max_pos: int,
    alpha: float = 1.0,
    beta: float = 32.0,
) -> Tensor:
    """
    YaRN (NTK-by-parts) frequencies: keep fast pairs, divide slow pairs by ``s``, blend.

    With ``lambda_i = 2*pi/theta_i`` and ``r_i = L / lambda_i``:
    ``theta_i' = (1 - gamma(r_i)) * theta_i / s + gamma(r_i) * theta_i``.
    Source: Peng et al. 2023, "YaRN", arXiv:2309.00071, Eqs. 8-13.

    Parameters
    ----------
    d_rot : int
        Rotated dimensions.
    base : float
        RoPE base.
    s : float
        Scale factor.
    original_max_pos : int
        Original training context ``L``.
    alpha, beta : float
        Ramp edges in turns.

    Returns
    -------
    Tensor
        Shape ``(d_rot // 2,)``, float64.
    """
    inv = rope_inv_freq(d_rot, base)
    r = original_max_pos * inv / (2 * math.pi)
    gamma = yarn_ramp(r, alpha, beta)
    return (1 - gamma) * inv / s + gamma * inv


def yarn_attention_factor(s: float) -> float:
    """
    YaRN attention factor ``sqrt(1/t) = 0.1 ln(s) + 1`` (1.0 when ``s <= 1``).

    Multiplying both cos and sin by it scales every logit by ``1/t``. Hugging Face calls it
    ``attention_factor``. Source: Peng et al. 2023, "YaRN", arXiv:2309.00071, Eq. 15.

    Parameters
    ----------
    s : float
        Scale factor.

    Returns
    -------
    float
        ``sqrt(1/t)``.

    Examples
    --------
    >>> round(yarn_attention_factor(8.0), 4)
    1.2079
    """
    if s <= 1.0:
        return 1.0
    return 0.1 * math.log(s) + 1.0


def yarn_rope_tables(
    d_rot: int,
    base: float,
    s: float,
    original_max_pos: int,
    pos: Tensor,
    alpha: float = 1.0,
    beta: float = 32.0,
) -> tuple[Tensor, Tensor]:
    """
    Cos and sin tables with YaRN frequencies, both multiplied by the attention factor.

    Use with :func:`apply_rope_tables` on both q and k.

    Parameters
    ----------
    d_rot : int
        Rotated dimensions.
    base : float
        RoPE base.
    s : float
        Scale factor.
    original_max_pos : int
        Original training context.
    pos : Tensor
        Positions, ``(T,)``.
    alpha, beta : float
        Ramp edges.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(cos, sin)``, each ``(T, d_rot // 2)``, float64.
    """
    inv = yarn_inv_freq(d_rot, base, s, original_max_pos, alpha, beta)
    cos, sin = rope_tables(pos, inv)
    m = yarn_attention_factor(s)
    return cos * m, sin * m


# =====================================================================================
# Part 3 · Group-wise weight quantization
# =====================================================================================


def _groups(w: Tensor, group: int) -> Tensor:
    """Reshape ``w`` to ``(n_groups, group)``: consecutive values along the last dim."""
    if w.shape[-1] % group:
        raise ValueError(f"last dim {w.shape[-1]} is not a multiple of group {group}")
    return w.reshape(-1, group)


def quantize_symmetric(w: Tensor, bits: int, group: int) -> tuple[Tensor, Tensor]:
    """
    Symmetric absmax quantization with one scale per group of consecutive values.

    ``scale = max|w_group| / q_max``, ``q = round(w / scale)`` with
    ``q_max = 2^(bits-1) - 1`` (127 for INT8, 7 for INT4). Groups run along the last
    dimension (the input dimension of a ``(out, in)`` weight). Source: lesson M18;
    Dettmers et al. 2022, "LLM.int8()", arXiv:2208.07339.

    Parameters
    ----------
    w : Tensor
        Weights; last dim divisible by ``group``.
    bits : int
        4 or 8.
    group : int
        Group size.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``q`` int8 of shape ``(n_groups, group)`` with values in ``[-q_max, q_max]``,
        and ``scale`` of shape ``(n_groups, 1)`` in the dtype of ``w``.
    """
    qmax = 2 ** (bits - 1) - 1
    wg = _groups(w, group)
    scale = wg.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / qmax
    q = torch.round(wg / scale).clamp(-qmax, qmax).to(torch.int8)
    return q, scale


def dequantize_symmetric(q: Tensor, scale: Tensor, shape: Sequence[int]) -> Tensor:
    """
    Invert :func:`quantize_symmetric`: ``w_hat = scale * q``.

    Parameters
    ----------
    q : Tensor
        Integer codes, ``(n_groups, group)``.
    scale : Tensor
        Scales, ``(n_groups, 1)``.
    shape : Sequence[int]
        Original weight shape.

    Returns
    -------
    Tensor
        Dequantized weights of shape ``shape`` in the dtype of ``scale``.
    """
    return (q.to(scale.dtype) * scale).reshape(tuple(shape))


def quantize_asymmetric(w: Tensor, bits: int, group: int) -> tuple[Tensor, Tensor, Tensor]:
    """
    Asymmetric (affine) quantization with a scale and an integer zero point per group.

    The range ``[min(w_min, 0), max(w_max, 0)]`` maps to ``[0, 2^bits - 1]``; including 0
    makes 0.0 exactly representable. Source: Jacob et al. 2018, arXiv:1712.05877.

    Parameters
    ----------
    w : Tensor
        Weights; last dim divisible by ``group``.
    bits : int
        4 or 8.
    group : int
        Group size.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        ``q`` uint8 ``(n_groups, group)`` in ``[0, 2^bits - 1]``, ``scale``
        ``(n_groups, 1)`` in the dtype of ``w``, ``zero`` int32 ``(n_groups, 1)``.
    """
    levels = 2**bits - 1
    wg = _groups(w, group)
    lo = wg.amin(dim=1, keepdim=True).clamp(max=0.0)
    hi = wg.amax(dim=1, keepdim=True).clamp(min=0.0)
    scale = (hi - lo).clamp(min=1e-12) / levels
    zero = torch.round(-lo / scale).clamp(0, levels)
    q = (torch.round(wg / scale) + zero).clamp(0, levels).to(torch.uint8)
    return q, scale, zero.to(torch.int32)


def dequantize_asymmetric(q: Tensor, scale: Tensor, zero: Tensor, shape: Sequence[int]) -> Tensor:
    """
    Invert :func:`quantize_asymmetric`: ``w_hat = scale * (q - zero)``.

    Parameters
    ----------
    q : Tensor
        Codes, ``(n_groups, group)``.
    scale : Tensor
        Scales, ``(n_groups, 1)``.
    zero : Tensor
        Zero points, ``(n_groups, 1)``.
    shape : Sequence[int]
        Original weight shape.

    Returns
    -------
    Tensor
        Dequantized weights of shape ``shape``.
    """
    return ((q.to(torch.int32) - zero).to(scale.dtype) * scale).reshape(tuple(shape))


def pack_int4(q: Tensor) -> Tensor:
    """
    Pack signed 4-bit codes two per byte.

    Layout: element ``2j`` goes in the low nibble (bits 0-3) of byte ``j``, element
    ``2j+1`` in the high nibble (bits 4-7); each nibble is 4-bit two's complement.

    Parameters
    ----------
    q : Tensor
        Integer codes in ``[-8, 7]``; last dim even.

    Returns
    -------
    Tensor
        uint8, same shape except the last dim is halved.

    Examples
    --------
    >>> pack_int4(torch.tensor([1, -1], dtype=torch.int8)).tolist()
    [241]
    """
    if q.shape[-1] % 2:
        raise ValueError("last dim must be even to pack int4")
    if q.numel() and (int(q.min()) < -8 or int(q.max()) > 7):
        raise ValueError("int4 codes must be in [-8, 7]")
    q16 = q.to(torch.int16)
    lo = q16[..., 0::2] & 0xF
    hi = q16[..., 1::2] & 0xF
    return (lo | (hi << 4)).to(torch.uint8)


def unpack_int4(packed: Tensor) -> Tensor:
    """
    Invert :func:`pack_int4`.

    Parameters
    ----------
    packed : Tensor
        uint8 bytes.

    Returns
    -------
    Tensor
        int8 codes in ``[-8, 7]``; the last dim is doubled.
    """
    p16 = packed.to(torch.int16)
    nibbles = torch.stack((p16 & 0xF, (p16 >> 4) & 0xF), dim=-1).flatten(-2)
    return torch.where(nibbles >= 8, nibbles - 16, nibbles).to(torch.int8)


def fake_quantize(w: Tensor, bits: int, group: int, symmetric: bool = True) -> Tensor:
    """
    Quantize then dequantize ``w`` ("fake quantization"), keeping shape and dtype.

    Parameters
    ----------
    w : Tensor
        Weights.
    bits : int
        4 or 8.
    group : int
        Group size.
    symmetric : bool
        Symmetric absmax if True, else asymmetric with zero point.

    Returns
    -------
    Tensor
        ``w_hat`` with the shape of ``w``.
    """
    if symmetric:
        q, scale = quantize_symmetric(w, bits, group)
        return dequantize_symmetric(q, scale, w.shape)
    q, scale, zero = quantize_asymmetric(w, bits, group)
    return dequantize_asymmetric(q, scale, zero, w.shape)


# ---------------------------------------------------------------- tiny model (given)

VOCAB = 32
CTX = 4


class TinyLM(nn.Module):
    """
    Next-token MLP language model: embed the last ``CTX`` tokens, 3 hidden layers, head.

    Linear layers: ``fc1``, ``fc2``, ``fc3`` (each 128 -> 128) and ``head`` (128 -> 32).
    All input sizes are multiples of 128, so group sizes 32, 64 and 128 all fit.
    """

    def __init__(self, d_emb: int = 32, hidden: int = 128) -> None:
        """
        Build the layers.

        Parameters
        ----------
        d_emb : int
            Embedding size.
        hidden : int
            Hidden width.
        """
        super().__init__()
        self.embed = nn.Embedding(VOCAB, d_emb)
        self.fc1 = nn.Linear(CTX * d_emb, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, VOCAB)

    def forward(self, x: Tensor) -> Tensor:
        """
        Logits for the next token.

        Parameters
        ----------
        x : Tensor
            Token ids, ``(N, CTX)``.

        Returns
        -------
        Tensor
            Logits, ``(N, VOCAB)``.
        """
        e = self.embed(x).flatten(1)
        z = F.gelu(self.fc1(e))
        z = F.gelu(self.fc2(z))
        z = F.gelu(self.fc3(z))
        return self.head(z)


def linear_layer_names(model: nn.Module) -> list[str]:
    """
    Names of all ``nn.Linear`` submodules, in order.

    Parameters
    ----------
    model : nn.Module
        Model.

    Returns
    -------
    list[str]
        For :class:`TinyLM`: ``["fc1", "fc2", "fc3", "head"]``.
    """
    return [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]


def make_lm_data(n: int, seed: int) -> tuple[Tensor, Tensor]:
    """
    Synthetic token stream from a fixed second-order rule with 10% noise.

    The next token is ``table[a, b]`` (``a, b`` the last two tokens) with probability
    0.9, else uniform. The table is fixed (seed 1234); ``seed`` only changes the stream.

    Parameters
    ----------
    n : int
        Number of (context, target) examples.
    seed : int
        Stream seed.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``x`` of shape ``(n, CTX)`` and ``y`` of shape ``(n,)``, int64.
    """
    table = np.random.default_rng(1234).integers(0, VOCAB, size=(VOCAB, VOCAB))
    rng = np.random.default_rng(seed)
    total = n + CTX
    seq = np.empty(total, dtype=np.int64)
    seq[:2] = rng.integers(0, VOCAB, size=2)
    noise = rng.random(total) < 0.1
    rand_tok = rng.integers(0, VOCAB, size=total)
    for t in range(2, total):
        seq[t] = rand_tok[t] if noise[t] else table[seq[t - 2], seq[t - 1]]
    idx = np.arange(n)[:, None] + np.arange(CTX)[None, :]
    x = torch.from_numpy(seq[idx])
    y = torch.from_numpy(seq[np.arange(n) + CTX])
    return x, y


def train_tiny_lm(
    seed: int = 0, steps: int = 400, batch: int = 256, lr: float = 3e-3
) -> tuple[TinyLM, tuple[Tensor, Tensor]]:
    """
    Train :class:`TinyLM` with AdamW on :func:`make_lm_data`; return it and a validation set.

    Parameters
    ----------
    seed : int
        Seed for init, data and batches.
    steps : int
        Optimizer steps.
    batch : int
        Batch size.
    lr : float
        Learning rate.

    Returns
    -------
    tuple[TinyLM, tuple[Tensor, Tensor]]
        The trained model (eval mode) and ``(x_val, y_val)``.
    """
    torch.manual_seed(seed)
    model = TinyLM()
    x, y = make_lm_data(30_000, seed=seed + 1)
    x_val, y_val = make_lm_data(8_000, seed=seed + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(0, x.shape[0], (batch,), generator=g)
        loss = F.cross_entropy(model(x[i]), y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval(), (x_val, y_val)


@torch.no_grad()
def eval_loss(model: nn.Module, x: Tensor, y: Tensor) -> float:
    """
    Mean cross-entropy in nats (perplexity is ``exp`` of this).

    Parameters
    ----------
    model : nn.Module
        Model.
    x : Tensor
        Contexts.
    y : Tensor
        Targets.

    Returns
    -------
    float
        Mean loss.
    """
    return float(F.cross_entropy(model(x), y))


# ---------------------------------------------------------------- core (model level)


@torch.no_grad()
def quantize_model(
    model: nn.Module,
    bits: int,
    group: int,
    keep: Sequence[str] = (),
    symmetric: bool = True,
) -> nn.Module:
    """
    Copy ``model`` with every ``nn.Linear`` weight fake-quantized, except layers in ``keep``.

    Biases and embeddings stay in full precision. The input model is not changed.

    Parameters
    ----------
    model : nn.Module
        Model to copy.
    bits : int
        4 or 8.
    group : int
        Group size.
    keep : Sequence[str]
        Linear layer names left in full precision.
    symmetric : bool
        Symmetric or asymmetric quantization.

    Returns
    -------
    nn.Module
        The quantized copy.
    """
    q_model = copy.deepcopy(model)
    keep_set = set(keep)
    for name, mod in q_model.named_modules():
        if isinstance(mod, nn.Linear) and name not in keep_set:
            mod.weight.copy_(fake_quantize(mod.weight, bits, group, symmetric))
    return q_model


def choose_high_precision_layers(
    model: nn.Module, x: Tensor, y: Tensor, bits: int, group: int, budget: float
) -> list[str]:
    """
    Pick linear layers to keep in full precision so the loss increase stays within budget.

    Open-ended: any strategy is fine. The test checks that
    ``eval_loss(quantize_model(model, bits, group, keep)) - eval_loss(model) <= budget``
    and that at most half of the linear weights are kept.

    This reference is greedy: start with every layer quantized; while over budget, keep
    the layer whose restoration lowers the loss the most per kept weight.

    Parameters
    ----------
    model : nn.Module
        Trained model.
    x, y : Tensor
        Evaluation data.
    bits : int
        Bits for the quantized layers.
    group : int
        Group size.
    budget : float
        Allowed loss increase in nats.

    Returns
    -------
    list[str]
        Layer names to keep in full precision.
    """
    base = eval_loss(model, x, y)
    names = linear_layer_names(model)
    sizes = {n: m.weight.numel() for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    keep: list[str] = []
    delta = eval_loss(quantize_model(model, bits, group, keep), x, y) - base
    while delta > budget and len(keep) < len(names):
        best_name, best_gain, best_delta = "", -math.inf, delta
        for n in names:
            if n in keep:
                continue
            d = eval_loss(quantize_model(model, bits, group, [*keep, n]), x, y) - base
            gain = (delta - d) / sizes[n]
            if gain > best_gain:
                best_name, best_gain, best_delta = n, gain, d
        keep.append(best_name)
        delta = best_delta
    return keep
