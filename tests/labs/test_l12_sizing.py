from conftest import load_lab

impl = load_lab("l12_sizing")

import pytest  # noqa: E402

Cfg = impl.ModelConfig

# Hand-computed tiny configs: d=4, h=2 (hd=2), kv=1, d_ff=8, V=10, L=2.
# attn = 4*2*2*2 + 4*1*2*2 = 48, norms = 8, one MLP = 3*4*8 = 96.
TINY = Cfg(vocab_size=10, d_model=4, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=8)
TINY_MOE = Cfg(
    vocab_size=10,
    d_model=4,
    n_layers=2,
    n_heads=2,
    n_kv_heads=1,
    d_ff=8,
    n_experts=4,
    experts_per_token=2,
    n_shared_experts=1,
)
LLAMA2_7B = Cfg(
    vocab_size=32_000, d_model=4096, n_layers=32, n_heads=32, n_kv_heads=32, d_ff=11_008
)
LLAMA2_70B = Cfg(
    vocab_size=32_000, d_model=8192, n_layers=80, n_heads=64, n_kv_heads=8, d_ff=28_672
)


def test_param_count_tiny_exact() -> None:
    assert TINY.head_dim == 2
    assert impl.param_count(TINY) == 80 + 2 * (48 + 8 + 96) + 4  # 388
    tied = Cfg(
        vocab_size=10, d_model=4, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=8, tied_embeddings=True
    )
    assert impl.param_count(tied) == 40 + 2 * 152 + 4
    assert impl.param_count(TINY, active=True) == impl.param_count(TINY)


def test_param_count_moe_exact() -> None:
    router = 4 * 4
    assert impl.param_count(TINY_MOE) == 80 + 2 * (48 + 8 + (4 + 1) * 96 + router) + 4
    assert impl.param_count(TINY_MOE, active=True) == 80 + 2 * (48 + 8 + (2 + 1) * 96 + router) + 4


def test_llama2_7b_exact() -> None:
    # Meta's released checkpoint has exactly 6,738,415,616 parameters.
    assert impl.param_count(LLAMA2_7B) == 6_738_415_616


def test_llama2_70b() -> None:
    assert impl.param_count(LLAMA2_70B) == 68_976_648_192  # released checkpoint, exact


def test_qwen3_32b() -> None:
    cfg = impl.QWEN3_32B
    total = impl.param_count(cfg)
    assert total == pytest.approx(32.8e9, rel=5e-3)
    non_embedding = total - 2 * cfg.vocab_size * cfg.d_model
    assert non_embedding == pytest.approx(31.2e9, rel=5e-3)


def test_qwen3_moe() -> None:
    cfg = impl.QWEN3_30B_A3B
    assert impl.param_count(cfg) == pytest.approx(30.5e9, rel=5e-3)
    assert impl.param_count(cfg, active=True) == pytest.approx(3.3e9, rel=3e-2)


def test_training_flops() -> None:
    assert impl.training_flops(1e9, 1e12) == 6e21
    # Llama 3 405B: 15.6T tokens -> reported 3.8e25 FLOPs.
    assert impl.training_flops(405e9, 15.6e12) == pytest.approx(3.8e25, rel=1e-2)


def test_chinchilla() -> None:
    assert impl.chinchilla_optimal_tokens(70e9) == pytest.approx(1.4e12)
    assert impl.chinchilla_optimal_tokens(1e9, tokens_per_param=100) == pytest.approx(1e11)
    n, d = impl.chinchilla_optimal_allocation(5.76e23)
    assert n == pytest.approx(69.28e9, rel=1e-3)
    assert d == pytest.approx(1.386e12, rel=1e-3)
    n, d = impl.chinchilla_optimal_allocation(1e24, tokens_per_param=50)
    assert 6 * n * d == pytest.approx(1e24)
    assert d / n == pytest.approx(50)


def test_gpu_hours_and_cost() -> None:
    assert impl.gpu_hours(3.6e18, 1e15, 0.5) == pytest.approx(2.0)
    assert impl.gpu_hours(3.6e18, 1e15, 1.0) == pytest.approx(1.0)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            impl.gpu_hours(1e18, 1e15, bad)
    assert impl.training_cost(1000.0, 2.5) == pytest.approx(2500.0)


def test_zero_paper_numbers() -> None:
    # ZeRO paper Fig. 1: Psi = 7.5B, N_d = 64, K = 12.
    gb = [impl.model_state_bytes_per_gpu(7.5e9, 64, s) / 1e9 for s in range(4)]
    assert gb == pytest.approx([120.0, 31.40625, 16.640625, 1.875])


def test_zero_invariants() -> None:
    for s in range(4):
        assert impl.model_state_bytes_per_gpu(1e9, 1, s) == pytest.approx(16e9)
    assert impl.model_state_bytes_per_gpu(1e9, 8, 3, optimizer_bytes=4) == pytest.approx(1e9)
    with pytest.raises(ValueError):
        impl.model_state_bytes_per_gpu(1e9, 8, 4)


def test_kv_cache() -> None:
    # Llama-2-70B, 4096 tokens, BF16: 2 * 80 * 8 * 128 * 4096 * 2 bytes = 1.25 GiB.
    assert impl.kv_cache_bytes(LLAMA2_70B, 4096) == 1_342_177_280
    assert impl.kv_cache_bytes(LLAMA2_70B, 4096, batch_size=3, bytes_per_elem=1) == 3 * 671_088_640
    mha = Cfg(vocab_size=32_000, d_model=8192, n_layers=80, n_heads=64, n_kv_heads=64, d_ff=28_672)
    assert impl.kv_cache_bytes(mha, 4096) == 8 * impl.kv_cache_bytes(LLAMA2_70B, 4096)
    assert impl.kv_cache_bytes(impl.QWEN3_32B, 32_768) == 8 * 2**30


# M13 worked example: Qwen3-32B, s = 4096, b = 1, h = 5120, BF16, FlashAttention.
SBH = 4096 * 1 * 5120  # about 2.1e7


def test_activation_qwen3_32b_matches_m13() -> None:
    cfg = impl.QWEN3_32B
    none = impl.activation_bytes_per_gpu(cfg, 4096)
    # 45.2 s*b*h bytes per layer (the M13 table), 64 layers.
    assert none == pytest.approx(45.2 * SBH * 64)
    assert none / 64 / 1e9 == pytest.approx(0.95, abs=0.01)  # "about 0.95 GB" per layer
    assert none / 1e9 == pytest.approx(60.67, abs=0.01)  # "about 61 GB" per sequence
    # 32k context: 8x the tokens, "about 485 GB".
    assert impl.activation_bytes_per_gpu(cfg, 32_768) / 1e9 == pytest.approx(485.3, abs=0.1)
    # Full recomputation: 2 s*b*h per layer for 64 layers ("about 2.7 GB")
    # plus one layer's working set ("~1 GB"); M13 rounds the sum to "3-4 GB".
    full = impl.activation_bytes_per_gpu(cfg, 4096, recompute="full")
    assert full == pytest.approx(2 * SBH * 64 + 45.2 * SBH)
    assert 3.0e9 < full < 4.0e9
    # TP = 8 with sequence parallelism divides everything by 8 ("about 7.6 GB").
    tp8 = impl.activation_bytes_per_gpu(cfg, 4096, tp=8)
    assert tp8 == pytest.approx(none / 8)
    assert tp8 / 1e9 == pytest.approx(7.58, abs=0.01)
    # Selective: drop the SwiGLU gate*up product (5h of the 22.6h elements),
    # so 45.2 - 10 = 35.2 s*b*h bytes per layer.
    sel = impl.activation_bytes_per_gpu(cfg, 4096, recompute="selective")
    assert sel == pytest.approx(35.2 * SBH * 64)
    # With SP the saved layer inputs are split too, so full + TP is also / tp.
    full_tp8 = impl.activation_bytes_per_gpu(cfg, 4096, recompute="full", tp=8)
    assert full_tp8 == pytest.approx(full / 8)


def test_activation_tiny_exact() -> None:
    # TINY: d=4, q=2*2=4, kv=1*2=2, d_ff=8 -> E = 16 + 8 + 4 + 24 = 52 elements/token/layer.
    assert impl.activation_bytes_per_gpu(TINY, 3) == 2 * 52 * 3 * 2
    assert impl.activation_bytes_per_gpu(TINY, 3, recompute="selective") == 2 * 44 * 3 * 2
    assert impl.activation_bytes_per_gpu(TINY, 3, recompute="full") == (2 * 4 + 52) * 3 * 2
    assert impl.activation_bytes_per_gpu(TINY, 3, micro_batch=5, bytes_per_elem=4) == (
        2 * 52 * 3 * 5 * 4
    )
    assert impl.activation_bytes_per_gpu(TINY, 3, tp=2) == pytest.approx(2 * 52 * 3)
    # MoE: gate, up, product for each active expert (2 routed + 1 shared).
    assert impl.activation_bytes_per_gpu(TINY_MOE, 1) == 2 * (28 + 3 * 3 * 8) * 1 * 2


def test_activation_ordering_and_errors() -> None:
    cfg = impl.QWEN3_32B
    modes = [
        impl.activation_bytes_per_gpu(cfg, 4096, recompute=m) for m in ("none", "selective", "full")
    ]
    assert modes[0] > modes[1] > modes[2]
    with pytest.raises(ValueError):
        impl.activation_bytes_per_gpu(cfg, 4096, recompute="partial")
    with pytest.raises(ValueError):
        impl.activation_bytes_per_gpu(cfg, 4096, tp=0)


def test_plan_32b() -> None:
    p = impl.plan(impl.QWEN3_32B, n_tokens=36e12, n_gpus=2048, mfu=0.4, usd_per_gpu_hour=2.0)
    n = impl.param_count(impl.QWEN3_32B)
    assert p["params"] == p["active_params"] == n
    assert p["flops"] == pytest.approx(6 * n * 36e12)
    assert p["gpu_hours"] == pytest.approx(p["flops"] / (989e12 * 0.4) / 3600)
    assert p["cost_usd"] == pytest.approx(2.0 * p["gpu_hours"])
    assert p["days"] == pytest.approx(p["gpu_hours"] / 2048 / 24)
    assert 90 < p["days"] < 110  # about 3 months on 2048 H100s
    assert p["model_state_gb_per_gpu"] == pytest.approx(16 * n / 2048 / 1e9)
    # The model state is tiny; activations dominate and the total adds them up.
    act = impl.activation_bytes_per_gpu(impl.QWEN3_32B, 4096) / 1e9
    assert p["activation_gb_per_gpu"] == pytest.approx(act)
    assert p["overhead_gb_per_gpu"] == 0.0
    assert p["total_gb_per_gpu"] == pytest.approx(p["model_state_gb_per_gpu"] + act)
    assert "state_gb_per_gpu" not in p


def test_plan_memory_options() -> None:
    cfg = impl.QWEN3_32B
    p = impl.plan(cfg, 36e12, 2048, seq_len=8192, micro_batch=2, recompute="full", overhead_gb=5)
    act = impl.activation_bytes_per_gpu(cfg, 8192, 2, "full") / 1e9
    assert p["activation_gb_per_gpu"] == pytest.approx(act)
    assert p["overhead_gb_per_gpu"] == 5.0
    assert p["total_gb_per_gpu"] == pytest.approx(p["model_state_gb_per_gpu"] + act + 5.0)


def test_plan_moe_uses_active_params() -> None:
    cfg = impl.QWEN3_30B_A3B
    p = impl.plan(cfg, n_tokens=1e12, n_gpus=64)
    assert p["flops"] == pytest.approx(6 * impl.param_count(cfg, active=True) * 1e12)
    assert p["model_state_gb_per_gpu"] == pytest.approx(16 * impl.param_count(cfg) / 64 / 1e9)
