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


def test_plan_32b() -> None:
    p = impl.plan(impl.QWEN3_32B, n_tokens=36e12, n_gpus=2048, mfu=0.4, usd_per_gpu_hour=2.0)
    n = impl.param_count(impl.QWEN3_32B)
    assert p["params"] == p["active_params"] == n
    assert p["flops"] == pytest.approx(6 * n * 36e12)
    assert p["gpu_hours"] == pytest.approx(p["flops"] / (989e12 * 0.4) / 3600)
    assert p["cost_usd"] == pytest.approx(2.0 * p["gpu_hours"])
    assert p["days"] == pytest.approx(p["gpu_hours"] / 2048 / 24)
    assert 90 < p["days"] < 110  # about 3 months on 2048 H100s
    assert p["state_gb_per_gpu"] == pytest.approx(16 * n / 2048 / 1e9)


def test_plan_moe_uses_active_params() -> None:
    cfg = impl.QWEN3_30B_A3B
    p = impl.plan(cfg, n_tokens=1e12, n_gpus=64)
    assert p["flops"] == pytest.approx(6 * impl.param_count(cfg, active=True) * 1e12)
    assert p["state_gb_per_gpu"] == pytest.approx(16 * impl.param_count(cfg) / 64 / 1e9)
