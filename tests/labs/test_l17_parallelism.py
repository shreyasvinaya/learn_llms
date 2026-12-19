from conftest import load_lab

impl = load_lab("l17_parallelism")

import functools  # noqa: E402
import math  # noqa: E402
from typing import Any  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

SEED = 0
N_STEPS = 3
BUCKET_BYTES = 600  # float64 grads of TinyMLP: 1024, 128, 384, 24 bytes
LAYER_PARAMS = (8 * 16 + 16, 16 * 3 + 3)  # fc1 144, fc2 51
N_PARAMS = sum(LAYER_PARAMS)  # 195: not divisible by 2 or 4, so ZeRO must pad
ATOL = 1e-6


# ---------- independent closed forms (lesson M13), kept apart from the lab ----------


def ring_sent(op: str, nbytes: int, p: int) -> float:
    factor = 2 if op == "all_reduce" else 1
    return factor * (p - 1) / p * nbytes


def measured(log: list[tuple[str, int]], p: int) -> float:
    return sum(ring_sent(op, n, p) for op, n in log)


def padded(n: int, p: int) -> int:
    return math.ceil(n / p) * p


def sent_params(strategy: str, p: int) -> int:
    """Numbers each strategy really sends: ZeRO sends its zero padding too."""
    if strategy == "zero1":
        return padded(N_PARAMS, p)  # one flat vector for the whole model
    if strategy == "zero3":
        return sum(padded(n, p) for n in LAYER_PARAMS)  # one flat vector per layer
    return N_PARAMS


def gather_moments(results: list[Any], layer_sizes: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    """Join the per-rank moment slices of each flat vector and drop the padding."""
    out = []
    for key in ("m", "v"):
        parts = []
        for i, n in enumerate(layer_sizes):
            parts.append(torch.cat([res[key][i] for res in results])[:n])
        out.append(torch.cat(parts))
    return tuple(out)


@functools.cache
def all_runs(world_size: int) -> list[Any]:
    """Start the processes once per world size (that is the slow part: ~1 s)."""
    return impl.run_distributed(impl.all_parts_worker, world_size, SEED, N_STEPS, BUCKET_BYTES)


def run(part: str, world_size: int) -> list[Any]:
    return impl.part_results(all_runs(world_size), part)


@functools.cache
def reference(optimizer: str) -> dict[str, torch.Tensor]:
    return impl.reference_train(SEED, N_STEPS, optimizer)


# ---------- provided pieces: sanity ----------


def test_run_distributed_smoke() -> None:
    assert impl.run_distributed(impl._rank_times_ten, 2) == [0, 10]


def test_adamw_helper_matches_torch() -> None:
    torch.manual_seed(0)
    p = torch.randn(10, dtype=torch.float64, requires_grad=True)
    q = p.detach().clone()
    cfg = impl.AdamWConfig()
    opt = torch.optim.AdamW(
        [p], lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps, weight_decay=cfg.weight_decay
    )
    st = impl.AdamShard(torch.zeros_like(q), torch.zeros_like(q))
    for _ in range(4):
        g = torch.randn(10, dtype=torch.float64)
        p.grad = g.clone()
        opt.step()
        impl.adamw_update_(q, g, st, cfg)
    torch.testing.assert_close(q, p.detach(), atol=1e-12, rtol=0)


def test_reference_differs_from_init() -> None:
    init = impl.flat_params(impl.make_model(SEED))
    assert init.numel() == N_PARAMS
    assert (reference("adamw")["params"] - init).abs().max() > 1e-3


# ---------- part 1: data parallel ----------


@pytest.mark.parametrize(
    ("world_size", "bucket_bytes"), [(2, None), (4, None), (2, BUCKET_BYTES), (4, BUCKET_BYTES)]
)
def test_ddp_matches_single_process(world_size: int, bucket_bytes: int | None) -> None:
    results = run("ddp" if bucket_bytes is None else "ddp_bucketed", world_size)
    ref = reference("sgd")["params"]
    for r, res in enumerate(results):
        assert torch.allclose(res["params"], ref, atol=ATOL, rtol=0), f"rank {r} differs"


@pytest.mark.parametrize(
    ("sizes", "cap"),
    [
        ([1024, 128, 512, 32], 600),
        ([1024, 128, 512, 32], 2048),
        ([10] * 7, 25),
        ([5, 100, 5, 5, 100, 1], 50),
        ([8], 4),
    ],
)
def test_make_buckets_contract(sizes: list[int], cap: int) -> None:
    buckets = impl.make_buckets(sizes, cap)
    order = [i for b in buckets for i in b]
    n = len(sizes)
    assert order in (list(range(n)), list(range(n - 1, -1, -1))), "buckets must be contiguous"
    for b in buckets:
        assert len(b) > 0
        total = sum(sizes[i] for i in b)
        assert total <= cap or len(b) == 1, f"bucket {b} holds {total} B > {cap} B"
    for b1, b2 in zip(buckets, buckets[1:], strict=False):
        merged = sum(sizes[i] for i in b1) + sum(sizes[i] for i in b2)
        assert merged > cap, f"buckets {b1} and {b2} fit together in {cap} B: close later"


def test_bucketed_ddp_sends_fewer_messages_same_bytes() -> None:
    plain, bucketed = run("ddp", 2)[0]["log"], run("ddp_bucketed", 2)[0]["log"]
    sizes = [p.numel() * p.element_size() for p in impl.make_model(SEED).parameters()]
    n_buckets = len(impl.make_buckets(sizes, BUCKET_BYTES))
    assert all(op == "all_reduce" for op, _ in plain + bucketed)
    assert len(plain) == N_STEPS * 4  # one all-reduce per tensor
    assert len(bucketed) == N_STEPS * n_buckets < len(plain)
    assert sum(n for _, n in plain) == sum(n for _, n in bucketed) == N_STEPS * N_PARAMS * 8


# ---------- part 2: ZeRO-1 and ZeRO-3 ----------


@pytest.mark.parametrize("world_size", [2, 4])
def test_zero1_matches_adamw(world_size: int) -> None:
    results = run("zero1", world_size)
    ref = reference("adamw")
    for r, res in enumerate(results):
        assert torch.allclose(res["params"], ref["params"], atol=ATOL, rtol=0), f"rank {r}"


@pytest.mark.parametrize("world_size", [2, 4])
def test_zero1_each_rank_holds_only_its_moment_slice(world_size: int) -> None:
    results = run("zero1", world_size)
    ref = reference("adamw")
    for res in results:
        # 1/P of the (zero-padded) optimizer state
        assert res["m"].numel() == res["v"].numel() == padded(N_PARAMS, world_size) // world_size
    # Adam hides a gradient that is P times too big (m / sqrt(v) does not change), so the
    # parameters alone would not catch a missing "/ world_size". The moments do.
    m, v = gather_moments([{"m": [r["m"]], "v": [r["v"]]} for r in results], (N_PARAMS,))
    torch.testing.assert_close(m, ref["exp_avg"], atol=1e-10, rtol=0)
    torch.testing.assert_close(v, ref["exp_avg_sq"], atol=1e-10, rtol=0)


@pytest.mark.parametrize("world_size", [2, 4])
def test_zero1_traffic_is_reduce_scatter_plus_all_gather(world_size: int) -> None:
    log = run("zero1", world_size)[0]["log"]
    ops = sorted(op for op, _ in log)
    assert ops == sorted(["reduce_scatter", "all_gather"] * N_STEPS), "use the provided wrappers"
    assert measured(log, world_size) == pytest.approx(
        N_STEPS * ring_sent("all_reduce", sent_params("zero1", world_size) * 8, world_size)
    )


@pytest.mark.parametrize("world_size", [2, 4])
def test_zero3_matches_adamw(world_size: int) -> None:
    results = run("zero3", world_size)
    ref = reference("adamw")["params"]
    for r, res in enumerate(results):
        assert torch.allclose(res["params"], ref, atol=ATOL, rtol=0), f"rank {r}"
        assert res["shard_numel"] == [padded(n, world_size) // world_size for n in LAYER_PARAMS]


@pytest.mark.parametrize("world_size", [2, 4])
def test_zero3_moments_are_the_adamw_moments(world_size: int) -> None:
    # Catches a gradient that is not averaged over ranks (see the ZeRO-1 moment test).
    results = run("zero3", world_size)
    ref = reference("adamw")
    m, v = gather_moments(results, LAYER_PARAMS)
    torch.testing.assert_close(m, ref["exp_avg"], atol=1e-10, rtol=0)
    torch.testing.assert_close(v, ref["exp_avg_sq"], atol=1e-10, rtol=0)


@pytest.mark.parametrize("world_size", [2, 4])
def test_zero3_regathers_for_backward(world_size: int) -> None:
    # Reshard after forward: each layer is gathered once for forward and once again
    # for backward. Saving the gathered weights for backward would give 2, not 4.
    log = run("zero3", world_size)[0]["log"]
    n_gather = sum(op == "all_gather" for op, _ in log)
    n_scatter = sum(op == "reduce_scatter" for op, _ in log)
    assert n_gather == N_STEPS * 2 * 2, "gather each layer in forward AND in backward"
    assert n_scatter == N_STEPS * 2
    assert measured(log, world_size) == pytest.approx(
        1.5 * N_STEPS * ring_sent("all_reduce", sent_params("zero3", world_size) * 8, world_size)
    )


# ---------- part 3: tensor parallel MLP ----------


def full_mlp() -> dict[str, torch.Tensor]:
    t = {k: v.clone().requires_grad_() for k, v in impl.make_tp_inputs(SEED).items()}
    y = F.gelu(t["X"] @ t["A"] + t["a"]) @ t["B"] + t["b"]
    (y * t["G"]).sum().backward()
    out = {"Y": y.detach()}
    for k in ("X", "A", "a", "B", "b"):
        g = t[k].grad
        assert g is not None
        out["d" + k] = g
    return out


def test_shard_mlp_params_splits() -> None:
    t = impl.make_tp_inputs(SEED)
    pieces = [impl.shard_mlp_params(t["A"], t["a"], t["B"], r, 4) for r in range(4)]
    torch.testing.assert_close(torch.cat([p[0] for p in pieces], dim=1), t["A"])
    torch.testing.assert_close(torch.cat([p[1] for p in pieces]), t["a"])
    torch.testing.assert_close(torch.cat([p[2] for p in pieces], dim=0), t["B"])
    assert pieces[1][0].shape == (8, 8) and pieces[1][2].shape == (8, 8)


@pytest.mark.parametrize("world_size", [2, 4])
def test_tp_mlp_output_and_grads_match(world_size: int) -> None:
    results = run("tp", world_size)
    ref = full_mlp()
    dA = ref["dA"].chunk(world_size, dim=1)
    da = ref["da"].chunk(world_size)
    dB = ref["dB"].chunk(world_size, dim=0)
    for r, res in enumerate(results):
        # the output bias is added once, after the all-reduce, not on every rank
        torch.testing.assert_close(res["Y"], ref["Y"], atol=ATOL, rtol=0)
        # f's backward all-reduce makes dX complete; g's backward must not sum again
        torch.testing.assert_close(res["dX"], ref["dX"], atol=ATOL, rtol=0)
        torch.testing.assert_close(res["db"], ref["db"], atol=ATOL, rtol=0)
        torch.testing.assert_close(res["dA_r"], dA[r], atol=ATOL, rtol=0)
        torch.testing.assert_close(res["da_r"], da[r], atol=ATOL, rtol=0)
        torch.testing.assert_close(res["dB_r"], dB[r], atol=ATOL, rtol=0)


@pytest.mark.parametrize("world_size", [2, 4])
def test_tp_one_all_reduce_each_way(world_size: int) -> None:
    log = run("tp", world_size)[0]["log"]
    msg = 8 * 8 * 8  # tokens * h * float64
    assert log == [("all_reduce", msg), ("all_reduce", msg)]


# ---------- part 4: communication volume (open-ended, graded by properties) ----------


@pytest.mark.parametrize(
    ("op", "factor"),
    [("all_reduce", 2), ("all_gather", 1), ("reduce_scatter", 1), ("all_to_all", 1)],
)
@pytest.mark.parametrize("p", [1, 2, 8, 64])
def test_ring_bytes_sent(op: str, factor: int, p: int) -> None:
    assert impl.ring_bytes_sent(op, 4096, p) == pytest.approx(factor * (p - 1) / p * 4096)


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("strategy", ["ddp", "zero1", "zero3"])
def test_comm_formula_matches_what_the_code_sends(strategy: str, world_size: int) -> None:
    log = run("ddp_bucketed" if strategy == "ddp" else strategy, world_size)[0]["log"]
    per_step = measured(log, world_size) / N_STEPS
    n = sent_params(strategy, world_size)  # count the zero padding: it is sent too
    got = impl.comm_bytes_per_rank(strategy, world_size, n_params=n, bytes_per_elem=8)
    assert got == pytest.approx(per_step)


@pytest.mark.parametrize("world_size", [2, 4])
def test_tp_formula_matches_what_the_code_sends(world_size: int) -> None:
    log = run("tp", world_size)[0]["log"]
    got = impl.comm_bytes_per_rank(
        "tp", world_size, tokens=8, hidden=8, bytes_per_elem=8, n_layers=1, allreduces_per_layer=2
    )
    assert got == pytest.approx(measured(log, world_size))


def test_comm_ratios_and_m13_numbers() -> None:
    n = 32_760_000_000  # Qwen3-32B
    for p in (2, 8, 64):
        ddp = impl.comm_bytes_per_rank("ddp", p, n_params=n)
        assert ddp == pytest.approx(2 * (p - 1) / p * 2 * n)  # ~2 x 2N bytes, BF16
        assert impl.comm_bytes_per_rank("zero1", p, n_params=n) == pytest.approx(ddp)
        assert impl.comm_bytes_per_rank("zero3", p, n_params=n) == pytest.approx(1.5 * ddp)
    # DDP traffic per GPU barely grows with P: ~2S
    assert impl.comm_bytes_per_rank("ddp", 1024, n_params=n) < 1.001 * 4 * n
    # M13 TP example: s=4096, b=1, h=5120, t=8, 4 all-reduces x 64 layers ~ 18.8 GB
    tp = impl.comm_bytes_per_rank("tp", 8, n_params=n, tokens=4096, hidden=5120, n_layers=64)
    assert tp == pytest.approx(18.8e9, rel=0.01)
    # TP volume does not depend on the parameter count
    assert (
        impl.comm_bytes_per_rank("tp", 8, n_params=1, tokens=4096, hidden=5120, n_layers=64) == tp
    )
