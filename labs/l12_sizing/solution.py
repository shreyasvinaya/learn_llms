"""
L12 reference solution: back-of-the-envelope sizing for a 30-40B LLM.

Sources for the formulas:

- Training compute ``C ~= 6 N D``: Kaplan et al., 2020, "Scaling Laws for
  Neural Language Models", https://arxiv.org/abs/2001.08361 (Sec. 2.1).
- Compute-optimal ``D ~= 20 N``: Hoffmann et al., 2022, "Training
  Compute-Optimal Large Language Models" (Chinchilla),
  https://arxiv.org/abs/2203.15556.
- Model-state memory ``(2 + 2 + K) * Psi`` bytes with ``K = 12`` for mixed
  precision Adam, and its ZeRO-1/2/3 partitions: Rajbhandari et al., 2020,
  "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models",
  https://arxiv.org/abs/1910.02054 (Sec. 3.1 and 5). PyTorch FSDP
  (Zhao et al., 2023, https://arxiv.org/abs/2304.11277) full sharding is ZeRO-3.
- Grouped-query attention (fewer K/V heads, smaller KV cache): Ainslie et
  al., 2023, https://arxiv.org/abs/2305.13245.
- SwiGLU feed-forward (three weight matrices): Shazeer, 2020,
  https://arxiv.org/abs/2002.05202.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

H100_BF16_DENSE_FLOPS = 989e12
"""Peak dense BF16 tensor-core FLOP/s of one H100 SXM (NVIDIA datasheet)."""


@dataclass(frozen=True)
class ModelConfig:
    """
    Shape of a decoder-only transformer with GQA attention and SwiGLU MLPs.

    Assumes no biases, RMSNorm (one weight vector per norm), and every layer
    either dense or MoE. Set ``n_experts = 0`` for a dense model.

    Parameters
    ----------
    vocab_size : int
        Number of tokens.
    d_model : int
        Residual stream width.
    n_layers : int
        Number of transformer blocks.
    n_heads : int
        Query heads.
    n_kv_heads : int
        Key/value heads (``n_heads`` for MHA, 1 for MQA, between for GQA).
    d_ff : int
        Hidden width of each SwiGLU MLP (each expert's width for MoE).
    head_dim : int, optional
        Per-head width. Defaults to ``d_model // n_heads``.
    tied_embeddings : bool, optional
        Whether the output projection reuses the input embedding matrix.
    n_experts : int, optional
        Routed experts per MoE layer; 0 means dense.
    experts_per_token : int, optional
        Routed experts each token uses (top-k).
    n_shared_experts : int, optional
        Always-on experts per MoE layer (DeepSeekMoE style).
    """

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    head_dim: int = 0
    tied_embeddings: bool = False
    n_experts: int = 0
    experts_per_token: int = 0
    n_shared_experts: int = 0

    def __post_init__(self) -> None:
        """Fill in the default ``head_dim``."""
        if self.head_dim == 0:
            object.__setattr__(self, "head_dim", self.d_model // self.n_heads)


# Qwen3-32B shapes (Qwen3 Technical Report, https://arxiv.org/abs/2505.09388;
# HF config.json). Reported: 32.8B total, 31.2B non-embedding parameters.
QWEN3_32B = ModelConfig(
    vocab_size=151_936,
    d_model=5120,
    n_layers=64,
    n_heads=64,
    n_kv_heads=8,
    head_dim=128,
    d_ff=25_600,
)

# Qwen3-30B-A3B: MoE with 128 experts, 8 active. Reported: 30.5B total, 3.3B active.
QWEN3_30B_A3B = ModelConfig(
    vocab_size=151_936,
    d_model=2048,
    n_layers=48,
    n_heads=32,
    n_kv_heads=4,
    head_dim=128,
    d_ff=768,
    n_experts=128,
    experts_per_token=8,
)


def _counts(cfg: ModelConfig) -> tuple[int, int, int, int]:
    """Return (embedding, attention+norms per layer, one MLP, router per layer) counts."""
    d, hd = cfg.d_model, cfg.head_dim
    embed = cfg.vocab_size * d * (1 if cfg.tied_embeddings else 2)
    attn = d * cfg.n_heads * hd * 2 + d * cfg.n_kv_heads * hd * 2  # Wq, Wo + Wk, Wv
    norms = 2 * d  # pre-attention and pre-MLP RMSNorm
    mlp = 3 * d * cfg.d_ff  # SwiGLU: W_gate, W_up, W_down
    router = d * cfg.n_experts
    return embed, attn + norms, mlp, router


def param_count(cfg: ModelConfig, active: bool = False) -> int:
    """
    Count parameters of a dense or MoE model.

    Per layer: attention ``d*(h*hd) * 2 + d*(h_kv*hd) * 2``, two RMSNorm
    vectors ``2d``, and SwiGLU MLP ``3 * d * d_ff`` (times the number of
    experts for MoE, plus a router ``d * E``). Plus the embedding
    ``V*d`` (twice if untied) and a final norm ``d``.

    Parameters
    ----------
    cfg : ModelConfig
        Model shape.
    active : bool, optional
        If True, count only parameters one token uses: the router, shared
        experts and ``experts_per_token`` routed experts. Same as total for
        a dense model.

    Returns
    -------
    int
        Number of parameters.

    Examples
    --------
    >>> round(param_count(QWEN3_32B) / 1e9, 1)
    32.8
    >>> round(param_count(QWEN3_30B_A3B) / 1e9, 1), round(param_count(QWEN3_30B_A3B, True) / 1e9, 2)
    (30.5, 3.35)
    """
    embed, attn, mlp, router = _counts(cfg)
    if cfg.n_experts == 0:
        n_mlp = 1
    else:
        routed = cfg.experts_per_token if active else cfg.n_experts
        n_mlp = routed + cfg.n_shared_experts
    per_layer = attn + n_mlp * mlp + router
    return embed + cfg.n_layers * per_layer + cfg.d_model


def training_flops(n_params: float, n_tokens: float) -> float:
    """
    Training compute ``C = 6 N D`` in FLOPs.

    2 FLOPs per parameter per token for the forward pass (one multiply, one
    add) and 4 for the backward pass (gradients w.r.t. activations and
    weights). Ignores attention-score FLOPs, which are small when
    ``seq_len << 6 * d_model``. For MoE, use active parameters.

    Parameters
    ----------
    n_params : float
        Parameters ``N`` (active parameters for MoE).
    n_tokens : float
        Training tokens ``D``.

    Returns
    -------
    float
        Total FLOPs.

    Examples
    --------
    >>> training_flops(1e9, 1e12)
    6e+21
    """
    return 6.0 * n_params * n_tokens


def chinchilla_optimal_tokens(n_params: float, tokens_per_param: float = 20.0) -> float:
    """
    Compute-optimal tokens for a model size: ``D = 20 N`` (Chinchilla).

    Parameters
    ----------
    n_params : float
        Parameters ``N``.
    tokens_per_param : float, optional
        The ratio ``D / N``; about 20 in Hoffmann et al. (2022).

    Returns
    -------
    float
        Tokens ``D``.

    Examples
    --------
    >>> chinchilla_optimal_tokens(70e9)
    1400000000000.0
    """
    return tokens_per_param * n_params


def chinchilla_optimal_allocation(
    flops: float, tokens_per_param: float = 20.0
) -> tuple[float, float]:
    """
    Split a compute budget into model size and tokens with ``D = r N``.

    From ``C = 6 N D`` and ``D = r N``: ``N = sqrt(C / (6 r))``, ``D = r N``.

    Parameters
    ----------
    flops : float
        Compute budget ``C``.
    tokens_per_param : float, optional
        The ratio ``r = D / N``.

    Returns
    -------
    n_params : float
        Optimal parameters.
    n_tokens : float
        Optimal tokens.

    Examples
    --------
    >>> n, d = chinchilla_optimal_allocation(5.76e23)  # Chinchilla's budget
    >>> round(n / 1e9), round(d / 1e12, 1)
    (69, 1.4)
    """
    n = math.sqrt(flops / (6.0 * tokens_per_param))
    return n, tokens_per_param * n


def gpu_hours(flops: float, peak_flops_per_gpu: float, mfu: float) -> float:
    """
    GPU-hours to run ``flops`` at a given model FLOPs utilisation (MFU).

    Parameters
    ----------
    flops : float
        Total training FLOPs.
    peak_flops_per_gpu : float
        Peak FLOP/s of one GPU in the training precision.
    mfu : float
        Achieved fraction of peak, in (0, 1]; 0.35-0.5 is typical for large
        dense runs.

    Returns
    -------
    float
        GPU-hours.

    Raises
    ------
    ValueError
        If ``mfu`` is not in (0, 1].

    Examples
    --------
    >>> gpu_hours(3.6e18, 1e15, 0.5)
    2.0
    """
    if not 0.0 < mfu <= 1.0:
        raise ValueError("mfu must be in (0, 1]")
    return flops / (peak_flops_per_gpu * mfu) / 3600.0


def training_cost(hours: float, usd_per_gpu_hour: float) -> float:
    """
    Dollar cost of ``hours`` GPU-hours.

    Parameters
    ----------
    hours : float
        GPU-hours.
    usd_per_gpu_hour : float
        Rental price per GPU per hour.

    Returns
    -------
    float
        Cost in USD.

    Examples
    --------
    >>> training_cost(1000.0, 2.5)
    2500.0
    """
    return hours * usd_per_gpu_hour


def model_state_bytes_per_gpu(
    n_params: float, n_gpus: int, zero_stage: int, optimizer_bytes: int = 12
) -> float:
    """
    Bytes per GPU for parameters, gradients and optimizer states under ZeRO.

    Mixed-precision Adam keeps BF16 params (2 bytes), BF16 grads (2 bytes),
    and ``K = 12`` bytes of FP32 optimizer state (master weights, momentum,
    variance) per parameter. ZeRO stage 1 shards the optimizer state over
    ``N_d`` data-parallel GPUs, stage 2 also shards gradients, stage 3 (=
    FSDP full sharding) also shards parameters:

    - stage 0: ``(2 + 2 + K) * Psi``
    - stage 1: ``2 Psi + 2 Psi + K Psi / N_d``
    - stage 2: ``2 Psi + (2 + K) Psi / N_d``
    - stage 3: ``(2 + 2 + K) Psi / N_d``

    Activations, temporary buffers and fragmentation are not included.

    Parameters
    ----------
    n_params : float
        Parameters ``Psi`` (total, not active, for MoE).
    n_gpus : int
        Data-parallel degree ``N_d`` (the GPUs the states are sharded over).
    zero_stage : int
        0, 1, 2 or 3.
    optimizer_bytes : int, optional
        ``K``, optimizer bytes per parameter.

    Returns
    -------
    float
        Bytes per GPU.

    Raises
    ------
    ValueError
        If ``zero_stage`` is not 0, 1, 2 or 3.

    Examples
    --------
    >>> model_state_bytes_per_gpu(7.5e9, 64, 0) / 1e9  # ZeRO paper, Fig. 1
    120.0
    """
    p, k, nd = n_params, optimizer_bytes, n_gpus
    if zero_stage == 0:
        return (2 + 2 + k) * p
    if zero_stage == 1:
        return 4 * p + k * p / nd
    if zero_stage == 2:
        return 2 * p + (2 + k) * p / nd
    if zero_stage == 3:
        return (2 + 2 + k) * p / nd
    raise ValueError("zero_stage must be 0, 1, 2 or 3")


def kv_cache_bytes(
    cfg: ModelConfig, seq_len: int, batch_size: int = 1, bytes_per_elem: int = 2
) -> int:
    """
    Bytes of KV cache: ``2 * layers * kv_heads * head_dim * seq * batch * bytes``.

    The 2 is for keys and values. Only the K/V heads count, which is why GQA
    shrinks the cache by ``n_heads / n_kv_heads``.

    Parameters
    ----------
    cfg : ModelConfig
        Model shape.
    seq_len : int
        Cached tokens per sequence.
    batch_size : int, optional
        Concurrent sequences.
    bytes_per_elem : int, optional
        2 for BF16/FP16, 1 for FP8.

    Returns
    -------
    int
        Bytes.

    Examples
    --------
    >>> kv_cache_bytes(QWEN3_32B, seq_len=32_768) / 2**30
    8.0
    """
    return 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * seq_len * batch_size * bytes_per_elem


def plan(
    cfg: ModelConfig,
    n_tokens: float,
    n_gpus: int,
    peak_flops_per_gpu: float = H100_BF16_DENSE_FLOPS,
    mfu: float = 0.4,
    usd_per_gpu_hour: float = 2.5,
    zero_stage: int = 3,
) -> dict[str, float]:
    """
    Combine the functions above into one training plan.

    Parameters
    ----------
    cfg : ModelConfig
        Model shape.
    n_tokens : float
        Training tokens.
    n_gpus : int
        GPUs in the job (all in one data-parallel group here).
    peak_flops_per_gpu : float, optional
        Peak FLOP/s per GPU.
    mfu : float, optional
        Model FLOPs utilisation.
    usd_per_gpu_hour : float, optional
        Price per GPU-hour.
    zero_stage : int, optional
        ZeRO stage for the memory estimate.

    Returns
    -------
    dict
        ``params``, ``active_params``, ``chinchilla_tokens``, ``flops``,
        ``gpu_hours``, ``days``, ``cost_usd``, ``state_gb_per_gpu``,
        ``kv_gb_32k``.
    """
    n_total = param_count(cfg)
    n_active = param_count(cfg, active=True)
    flops = training_flops(n_active, n_tokens)
    hours = gpu_hours(flops, peak_flops_per_gpu, mfu)
    return {
        "params": n_total,
        "active_params": n_active,
        "chinchilla_tokens": chinchilla_optimal_tokens(n_total),
        "flops": flops,
        "gpu_hours": hours,
        "days": hours / n_gpus / 24,
        "cost_usd": training_cost(hours, usd_per_gpu_hour),
        "state_gb_per_gpu": model_state_bytes_per_gpu(n_total, n_gpus, zero_stage) / 1e9,
        "kv_gb_32k": kv_cache_bytes(cfg, 32_768) / 1e9,
    }


if __name__ == "__main__":
    # A Qwen3-32B-shaped model on 36T tokens (Qwen3's reported pre-training size).
    for key, value in plan(QWEN3_32B, n_tokens=36e12, n_gpus=2048).items():
        print(f"{key:>18}: {value:,.4g}")
