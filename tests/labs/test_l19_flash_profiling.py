from conftest import load_lab

impl = load_lab("l19_flash_profiling")

import math  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from typing import Any  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.profiler import ProfilerActivity, profile, record_function  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

SHAPES = [
    # (B, H, T, d, block_q, block_k)
    (2, 3, 64, 16, 16, 16),
    (1, 2, 100, 32, 32, 16),  # T not a multiple of either block
    (2, 1, 37, 8, 16, 8),
    (1, 1, 1, 8, 4, 4),
    (1, 2, 50, 16, 64, 64),  # one block bigger than T
]


def qkv(
    b: int, h: int, t: int, d: int, dtype: torch.dtype = torch.float32, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(b, h, t, d, generator=g, dtype=dtype) for _ in range(3))
    return q, k, v


def naive_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool
) -> torch.Tensor:
    s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if causal:
        t = q.shape[2]
        s = s.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool), 1), float("-inf"))
    return torch.softmax(s, dim=-1) @ v


# ---------- part 1: block pairs and forward ----------


@pytest.mark.parametrize(("t", "bq", "bk"), [(64, 16, 16), (100, 32, 16), (37, 16, 8), (9, 4, 6)])
@pytest.mark.parametrize("causal", [True, False])
def test_block_pairs_match_brute_force(t: int, bq: int, bk: int, causal: bool) -> None:
    rows = torch.arange(t)[:, None]
    cols = torch.arange(t)[None, :]
    visible = cols <= rows if causal else torch.ones(t, t, dtype=torch.bool)
    expected = set()
    for i in range(math.ceil(t / bq)):
        for j in range(math.ceil(t / bk)):
            if visible[i * bq : (i + 1) * bq, j * bk : (j + 1) * bk].any():
                expected.add((i, j))
    got = impl.block_pairs(t, t, bq, bk, causal)
    assert sorted(got) == sorted(expected)
    assert len(got) == len(set(got))


def test_block_pairs_causal_skips_about_half() -> None:
    n = 4096 // 128
    assert len(impl.block_pairs(4096, 4096, 128, 128, causal=True)) == n * (n + 1) // 2
    assert len(impl.block_pairs(4096, 4096, 128, 128, causal=False)) == n * n


@pytest.mark.parametrize(("b", "h", "t", "d", "bq", "bk"), SHAPES)
@pytest.mark.parametrize("causal", [False, True])
def test_forward_matches_sdpa(
    b: int, h: int, t: int, d: int, bq: int, bk: int, causal: bool
) -> None:
    q, k, v = qkv(b, h, t, d)
    out, lse = impl.flash_attention_forward(q, k, v, causal=causal, block_q=bq, block_k=bk)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert out.shape == ref.shape and out.dtype == torch.float32
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    s = q @ k.transpose(-2, -1) / math.sqrt(d)
    if causal:
        s = s.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool), 1), float("-inf"))
    assert lse.shape == (b, h, t)
    torch.testing.assert_close(lse.float(), torch.logsumexp(s, dim=-1), atol=1e-5, rtol=1e-5)


def test_forward_cross_attention_lengths() -> None:
    g = torch.Generator().manual_seed(1)
    q = torch.randn(2, 2, 30, 16, generator=g)
    k = torch.randn(2, 2, 47, 16, generator=g)
    v = torch.randn(2, 2, 47, 16, generator=g)
    out, _ = impl.flash_attention_forward(q, k, v, causal=False, block_q=8, block_k=16)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v), atol=1e-5, rtol=1e-5)


def test_forward_is_stable_for_huge_scores() -> None:
    # Scores near 1e4: exp() without the running max overflows to inf and gives NaN.
    q, k, v = qkv(1, 2, 48, 16, seed=3)
    q, k = q * 30, k * 30
    out, lse = impl.flash_attention_forward(q, k, v, causal=True, block_q=16, block_k=8)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    ref = naive_attention(q.double(), k.double(), v.double(), causal=True)
    torch.testing.assert_close(out.double(), ref, atol=1e-4, rtol=1e-4)


def test_forward_rescales_when_the_max_moves() -> None:
    # Keys grow along the sequence, so each new block raises the running max.
    # Forgetting to rescale the old sum and output by exp(m_old - m_new) fails here.
    q, k, v = qkv(1, 1, 64, 8, seed=4)
    k = k + torch.linspace(0, 6, 64)[None, None, :, None] * q.mean(dim=2, keepdim=True)
    out, _ = impl.flash_attention_forward(q, k, v, causal=False, block_q=64, block_k=8)
    torch.testing.assert_close(out, naive_attention(q, k, v, False), atol=1e-5, rtol=1e-5)


class _LargestTensor(TorchDispatchMode):
    """Record the element count of the largest tensor any op creates."""

    def __init__(self) -> None:
        super().__init__()
        self.largest = 0

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        out = func(*args, **(kwargs or {}))
        for x in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(x, torch.Tensor):
                self.largest = max(self.largest, x.numel())
        return out


def test_forward_and_backward_never_build_t_by_t() -> None:
    # The point of tiling: no op makes a tensor as big as the score matrix.
    # Computing softmax(Q K^T) V in one go, or making a full T x T mask, fails here.
    b, h, t, d = 1, 2, 128, 8
    q, k, v = qkv(b, h, t, d, seed=10)
    do = torch.randn(b, h, t, d, generator=torch.Generator().manual_seed(11))
    with _LargestTensor() as fwd:
        out, lse = impl.flash_attention_forward(q, k, v, causal=True, block_q=16, block_k=16)
    with _LargestTensor() as bwd:
        impl.flash_attention_backward(q, k, v, out, lse, do, causal=True, block_q=16, block_k=16)
    assert fwd.largest <= b * h * t * d, "forward made a tensor of size T x T (use tiles)"
    assert bwd.largest <= b * h * t * d, "backward made a tensor of size T x T (use tiles)"


def _matmul_flops(fn: Callable[[], object]) -> int:
    with FlopCounterMode(display=False) as counter:
        fn()
    return counter.get_total_flops()


def test_causal_skips_future_tiles() -> None:
    # 8 x 8 tiles; causal needs 36 of them (8 * 9 / 2). Masking every tile but
    # computing all 64 gives the right numbers and fails here.
    b, h, t, d = 1, 2, 128, 8
    q, k, v = qkv(b, h, t, d, seed=12)
    do = torch.randn(b, h, t, d, generator=torch.Generator().manual_seed(13))
    fwd: dict[bool, int] = {}
    bwd: dict[bool, int] = {}
    for causal in (True, False):
        out, lse = impl.flash_attention_forward(q, k, v, causal=causal, block_q=16, block_k=16)
        fwd[causal] = _matmul_flops(
            lambda c=causal: impl.flash_attention_forward(q, k, v, c, 16, 16)
        )
        bwd[causal] = _matmul_flops(
            lambda c=causal, o=out, s=lse: impl.flash_attention_backward(
                q, k, v, o, s, do, c, 16, 16
            )
        )
    assert fwd[True] / fwd[False] == pytest.approx(36 / 64, abs=0.05), "forward: skip tiles"
    assert bwd[True] / bwd[False] == pytest.approx(36 / 64, abs=0.05), "backward: skip tiles"


def test_forward_bf16_inputs() -> None:
    q, k, v = qkv(1, 2, 40, 16, dtype=torch.bfloat16)
    out, lse = impl.flash_attention_forward(q, k, v, causal=True, block_q=16, block_k=16)
    assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
    ref = naive_attention(q.float(), k.float(), v.float(), causal=True)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


# ---------- part 2: backward ----------


@pytest.mark.parametrize(("b", "h", "t", "d", "bq", "bk"), SHAPES[:3])
@pytest.mark.parametrize("causal", [False, True])
def test_backward_matches_autograd(
    b: int, h: int, t: int, d: int, bq: int, bk: int, causal: bool
) -> None:
    q, k, v = (x.requires_grad_() for x in qkv(b, h, t, d, dtype=torch.float64, seed=5))
    g = torch.Generator().manual_seed(6)
    do = torch.randn(b, h, t, d, generator=g, dtype=torch.float64)
    ref = naive_attention(q, k, v, causal)
    ref_grads = torch.autograd.grad(ref, (q, k, v), do)
    out = impl.flash_attention(q, k, v, causal=causal, block_q=bq, block_k=bk)
    grads = torch.autograd.grad(out, (q, k, v), do)
    for got, want in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-8)


def test_backward_function_uses_saved_lse() -> None:
    q, k, v = qkv(2, 2, 45, 16, seed=7)
    do = torch.randn_like(q)
    out, lse = impl.flash_attention_forward(q, k, v, causal=True, block_q=16, block_k=8)
    dq, dk, dv = impl.flash_attention_backward(
        q, k, v, out, lse, do, causal=True, block_q=16, block_k=8
    )
    qr, kr, vr = (x.clone().requires_grad_() for x in (q, k, v))
    ref = F.scaled_dot_product_attention(qr, kr, vr, is_causal=True)
    want = torch.autograd.grad(ref, (qr, kr, vr), do)
    for got, w in zip((dq, dk, dv), want, strict=True):
        torch.testing.assert_close(got, w, atol=1e-4, rtol=1e-4)


def test_gradcheck_small() -> None:
    q, k, v = (x.requires_grad_() for x in qkv(1, 1, 7, 4, dtype=torch.float64, seed=8))
    assert torch.autograd.gradcheck(
        lambda a, b, c: impl.flash_attention(a, b, c, causal=True, block_q=3, block_k=2),
        (q, k, v),
    )


def test_backward_saves_no_t_by_t_tensor() -> None:
    # Recomputation means the autograd graph keeps O(T) extra memory, not O(T^2).
    b, h, t, d = 1, 2, 96, 8
    q, k, v = (x.requires_grad_() for x in qkv(b, h, t, d))
    saved: list[torch.Tensor] = []

    def pack(x: torch.Tensor) -> torch.Tensor:
        saved.append(x)
        return x

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        out = impl.flash_attention(q, k, v, causal=True, block_q=32, block_k=32)
    assert saved, "save tensors for backward with ctx.save_for_backward"
    assert max(x.numel() for x in saved) <= b * h * t * d
    out.sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None


# ---------- part 3: memory ----------


def test_memory_closed_form() -> None:
    m = impl.attention_extra_memory_bytes(1, 64, 32768, 128, torch.bfloat16)
    assert m["naive"] == 128 * 2**30  # 128 GiB: the M09 number
    assert m["flash"] == 8 * 2**20  # 8 MiB of fp32 log-sum-exp
    m32 = impl.attention_extra_memory_bytes(4, 8, 2048, 64, torch.float32)
    assert m32 == {"naive": 4 * 8 * 2048 * 2048 * 4, "flash": 4 * 8 * 2048 * 4}
    # The head dimension does not change the extra memory.
    assert impl.attention_extra_memory_bytes(4, 8, 2048, 256, torch.float32) == m32


def _extra_saved_bytes(
    fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> int:
    inputs = {x.untyped_storage().data_ptr() for x in (q, k, v)}
    seen: dict[int, int] = {}

    def pack(x: torch.Tensor) -> torch.Tensor:
        ptr = x.untyped_storage().data_ptr()
        if ptr not in inputs:
            seen[ptr] = x.untyped_storage().nbytes()
        return x

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        out = fn(q, k, v)
    out_ptr = out.untyped_storage().data_ptr()
    return sum(n for p, n in seen.items() if p != out_ptr)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_memory_matches_what_autograd_saves(dtype: torch.dtype) -> None:
    b, h, t, d = 2, 3, 64, 16
    q, k, v = (x.requires_grad_() for x in qkv(b, h, t, d, dtype=dtype))
    expected = impl.attention_extra_memory_bytes(b, h, t, d, dtype)
    naive = _extra_saved_bytes(lambda a, c, e: naive_attention(a, c, e, False), q, k, v)
    assert naive == expected["naive"]
    flash = _extra_saved_bytes(
        lambda a, c, e: impl.flash_attention(a, c, e, block_q=16, block_k=16), q, k, v
    )
    assert flash == expected["flash"]


# ---------- part 4: precision ----------


def test_sequential_sum_matches_sum_in_fp64() -> None:
    x = torch.randn(300, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(impl.sequential_sum(x, torch.float64), x.sum(0))


def test_sequential_sum_rounds_every_step() -> None:
    # 256 + 1 is not representable in bf16 (8 significand bits): a bf16
    # accumulator stays at 256. Summing in fp32 and rounding once gives 512.
    x = torch.cat([torch.tensor([256.0]), torch.ones(256)]).to(torch.bfloat16)
    got = impl.sequential_sum(x, torch.bfloat16)
    assert got.dtype == torch.bfloat16
    assert float(got) == 256.0
    assert float(impl.sequential_sum(x, torch.float32)) == 512.0


def test_accumulation_error_ordering_and_growth() -> None:
    small = impl.accumulation_errors(n=256, k=64, seed=0)
    big = impl.accumulation_errors(n=4096, k=64, seed=0)
    assert big["bf16"] > 100 * big["fp32"]
    assert big["fp32"] < 1e-5
    assert big["bf16"] > 0.1
    assert big["bf16"] > 3 * small["bf16"]  # bf16 error grows with the number of terms


def test_matmul_with_accumulator() -> None:
    g = torch.Generator().manual_seed(1)
    a = torch.randn(6, 40, generator=g).to(torch.bfloat16)
    b = torch.randn(40, 5, generator=g).to(torch.bfloat16)
    got = impl.matmul_with_accumulator(a, b, torch.float32)
    assert got.dtype == torch.float32 and got.shape == (6, 5)
    torch.testing.assert_close(got.double(), a.double() @ b.double(), atol=1e-5, rtol=1e-5)
    e = impl.matmul_errors(m=32, k=2048, n=32, seed=0)
    assert e["bf16"] > 100 * e["fp32"]
    assert e["fp32"] < 1e-5


def test_fp16_overflows_bf16_does_not() -> None:
    c = impl.cast_values(1e5)
    assert math.isinf(c["float16"])
    assert math.isfinite(c["bfloat16"]) and abs(c["bfloat16"] - 1e5) / 1e5 < 1e-2
    assert c["float32"] == 1e5
    c = impl.cast_values(60000.0)  # below the fp16 max (65504): finite in both
    assert math.isfinite(c["float16"]) and math.isfinite(c["bfloat16"])
    big = impl.cast_values(1e38)
    assert math.isinf(big["float16"]) and math.isfinite(big["bfloat16"])


# ---------- part 5: profiling ----------


def _synthetic_profile(nested_compute: bool) -> tuple[profile, dict[str, float]]:
    """Profile sleeps of 40 / 20 / 5 / 5 ms; also time each region with a clock."""
    a = torch.randn(192, 192, generator=torch.Generator().manual_seed(0))
    wall = dict.fromkeys(("data", "forward", "backward", "optimizer"), 0.0)

    def forward() -> None:
        nonlocal a
        if nested_compute:  # ~20 ms of real ops inside the region
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 0.02:
                a = torch.tanh(a @ a)
        else:
            time.sleep(0.02)

    work = {
        "data": lambda: time.sleep(0.04),
        "forward": forward,
        "backward": lambda: time.sleep(0.005),
        "optimizer": lambda: time.sleep(0.005),
    }
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(2):
            for name, fn in work.items():
                with record_function(name):
                    t0 = time.perf_counter()
                    fn()
                    wall[name] += time.perf_counter() - t0
    total = sum(wall.values())
    return prof, {name: t / total for name, t in wall.items()}


@pytest.mark.parametrize("nested_compute", [False, True])
def test_time_fractions_on_known_profile(nested_compute: bool) -> None:
    # Ground truth: the wall-clock time of each region, measured with a clock
    # (sleeps can overrun on a busy machine). The forward region holds real ops
    # in one case, so "self" time (children excluded) would be wrong there.
    prof, wall = _synthetic_profile(nested_compute)
    f = impl.time_fractions(prof)
    assert set(f) == {"data", "forward", "backward", "optimizer"}
    assert sum(f.values()) == pytest.approx(1.0, abs=1e-6)
    for name in f:  # "self" time would put forward near 0 with nested ops
        assert f[name] == pytest.approx(wall[name], abs=0.1), name
    first, second = sorted(wall.values(), reverse=True)[:2]
    if first - second > 0.1:  # a clear winner on the clock
        assert impl.bottleneck(f) == max(wall, key=lambda name: wall[name])


def test_bottleneck() -> None:
    assert impl.bottleneck({"data": 0.1, "forward": 0.3, "backward": 0.5, "optimizer": 0.1}) == (
        "backward"
    )


def _median_step_s(model: torch.nn.Module, opt: torch.optim.Optimizer) -> float:
    x, y = impl.TokenBatches(1, seed=9)[0]
    times = []
    for _ in range(4):
        t0 = time.perf_counter()
        model(x, y).backward()
        opt.step()
        opt.zero_grad()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def test_profiler_finds_the_planted_stall() -> None:
    torch.manual_seed(0)
    model = impl.TinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    _median_step_s(model, opt)  # warm up
    n = 5
    t0 = time.perf_counter()
    clean = impl.profile_training(model, impl.make_loader(impl.TokenBatches(n)), opt, n)
    step_under_profiler = (time.perf_counter() - t0) / n  # includes profiler overhead
    f_clean = impl.time_fractions(clean)
    # Size the stall to this machine: 6x a profiled step, so data is ~85% of a step.
    stall = max(0.01, 6 * step_under_profiler)
    stalled = impl.profile_training(
        model, impl.make_loader(impl.TokenBatches(n, stall_s=stall)), opt, n
    )
    f_stall = impl.time_fractions(stalled)
    assert impl.bottleneck(f_stall) == "data"
    assert f_stall["data"] > 0.5
    assert impl.bottleneck(f_clean) != "data"
    assert f_clean["data"] < 0.2
    for f in (f_clean, f_stall):
        assert all(f[name] > 0 for name in ("forward", "backward", "optimizer"))


def test_profile_training_trains() -> None:
    torch.manual_seed(0)
    model = impl.TinyLM()
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    impl.profile_training(model, impl.make_loader(impl.TokenBatches(2)), opt, 2)
    changed = [not torch.equal(b, p) for b, p in zip(before, model.parameters(), strict=True)]
    assert all(changed)


# ---------- part 6: MFU ----------


def test_train_flops_per_token_closed_form() -> None:
    # Qwen3-32B-like (M13): N = 32.76e9, L = 64, d_attn = 64 * 128, s = 4096.
    n, L, da, s = 32.76e9, 64, 8192, 4096
    full = impl.train_flops_per_token(int(n), L, da, s, causal=False)
    half = impl.train_flops_per_token(int(n), L, da, s, causal=True)
    assert full == pytest.approx(6 * n + 12 * L * da * s)
    assert half == pytest.approx(6 * n + 6 * L * da * s)
    assert (full - 6 * n) / (6 * n) == pytest.approx(0.131, abs=0.005)  # M13: ~13%


def test_mfu_formula() -> None:
    assert impl.mfu(1960.0, 6 * 32e9, 989e12) == pytest.approx(0.3804, abs=1e-3)  # Olmo 3, M13


def test_matmul_params() -> None:
    m = impl.TinyLM(vocab=64, d_model=128, n_layers=2)
    assert impl.matmul_params(m) == 2 * 12 * 128 * 128 + 64 * 128


def test_measured_mfu_is_sane() -> None:
    # Open-ended part: you choose sizes, warmup and timing. Graded by properties.
    torch.manual_seed(0)
    peak = impl.measure_peak_flops()
    g = torch.Generator().manual_seed(0)
    a = torch.randn(512, 512, generator=g)
    a @ a
    t0 = time.perf_counter()
    for _ in range(3):
        a @ a
    ours = 3 * 2 * 512**3 / (time.perf_counter() - t0)
    assert peak > 0.5 * ours, "the peak must be at least what a plain 512 matmul reaches"

    model = impl.TinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = impl.TokenBatches(1, seed=2)[0]
    r = impl.measure_step_mfu(model, opt, x, y, peak)
    fpt = [
        impl.train_flops_per_token(impl.matmul_params(model), 2, 128, x.shape[1], causal=c)
        for c in (True, False)
    ]
    assert any(r["flops_per_token"] == pytest.approx(f) for f in fpt), "state your convention"
    assert r["mfu"] == pytest.approx(r["tokens_per_s"] * r["flops_per_token"] / peak, rel=1e-6)
    assert 0.0 < r["mfu"] <= 1.0
    step_s = _median_step_s(model, opt)
    assert 0.25 < r["tokens_per_s"] * step_s / x.numel() < 4.0
