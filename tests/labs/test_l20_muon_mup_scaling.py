from conftest import load_lab

impl = load_lab("l20_muon_mup_scaling")

import math  # noqa: E402
from collections.abc import Iterator  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

COEFFS = (3.4445, -4.7750, 2.0315)


@pytest.fixture(autouse=True, scope="module")
def _one_thread() -> Iterator[None]:
    # These tensors are tiny: one thread is faster, and much faster on a busy machine.
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _ns_reference(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Closed form of Newton-Schulz: apply the scalar quintic to each singular value (SVD)."""
    U, S, Vh = torch.linalg.svd(G.double(), full_matrices=False)
    s = S / torch.linalg.matrix_norm(G.double())  # Frobenius normalization
    a, b, c = COEFFS
    for _ in range(steps):
        s = a * s + b * s**3 + c * s**5
    return (U * s) @ Vh


def _polar(G: torch.Tensor) -> torch.Tensor:
    U, _, Vh = torch.linalg.svd(G.double(), full_matrices=False)
    return U @ Vh


def _rms(x: torch.Tensor) -> float:
    return float(x.double().pow(2).mean().sqrt())


# =====================================================================================
# Part 1: Muon
# =====================================================================================


@pytest.mark.parametrize("shape", [(32, 128), (128, 32), (64, 64), (100, 37)])
def test_newton_schulz_matches_singular_value_closed_form(shape: tuple[int, int]) -> None:
    G = torch.randn(*shape, generator=_gen(0))
    got = impl.newton_schulz5(G)
    assert got.shape == G.shape and got.dtype == G.dtype
    torch.testing.assert_close(got.double(), _ns_reference(G), atol=2e-4, rtol=1e-3)


@pytest.mark.parametrize("shape", [(32, 128), (128, 32), (64, 256), (100, 37)])
def test_newton_schulz_singular_values_in_muon_band(shape: tuple[int, int]) -> None:
    # Rectangular Gaussian matrices have no tiny singular values, so all land in the band
    # that 5 quintic steps produce (about 0.68 to 1.20, measured). Not exactly 1: an SVD
    # polar factor would fail the second assert.
    s = torch.linalg.svdvals(impl.newton_schulz5(torch.randn(*shape, generator=_gen(1))))
    assert s.min() > 0.65 and s.max() < 1.25, (s.min(), s.max())
    assert (s - 1).abs().max() > 0.05


def test_newton_schulz_close_to_polar_factor() -> None:
    G = torch.randn(64, 256, generator=_gen(2))
    orth, P = impl.newton_schulz5(G).double(), _polar(G)
    rel = float((orth - P).norm() / P.norm())
    cos = float((orth * P).sum() / (orth.norm() * P.norm()))
    assert rel < 0.3 and cos > 0.97, (rel, cos)


def test_newton_schulz_scale_and_transpose_invariant() -> None:
    # Fails if the Frobenius normalization is missing: singular values > ~1.5 blow up.
    G = torch.randn(48, 96, generator=_gen(3))
    base = impl.newton_schulz5(G)
    torch.testing.assert_close(impl.newton_schulz5(1000.0 * G), base, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(impl.newton_schulz5(G.T), base.T, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(impl.newton_schulz5(1e6 * G)).all()


@pytest.mark.parametrize("shape", [(256, 1024), (1024, 256), (64, 64), (100, 37)])
def test_muon_update_scale_gives_rms_0p2(shape: tuple[int, int]) -> None:
    assert impl.muon_update_scale(shape) == pytest.approx(0.2 * math.sqrt(max(shape)))
    G = torch.randn(*shape, generator=_gen(4))
    assert _rms(impl.muon_update_scale(shape) * _polar(G)) == pytest.approx(0.2, rel=1e-6)


@pytest.mark.parametrize(("nesterov", "weight_decay"), [(True, 0.0), (False, 0.0), (True, 0.1)])
def test_muon_matches_torch_optim_muon(nesterov: bool, weight_decay: float) -> None:
    # torch.optim.Muon keeps an EMA buffer and runs Newton-Schulz in bfloat16, so we
    # compare whole trajectories with a ~1% tolerance. A wrong Nesterov form is ~30% off.
    w0 = torch.randn(48, 96, generator=_gen(5)) * 0.1
    grads = [torch.randn(48, 96, generator=_gen(10 + t)) for t in range(6)]
    a, b = nn.Parameter(w0.clone()), nn.Parameter(w0.clone())
    ours = impl.Muon([a], lr=0.02, momentum=0.9, nesterov=nesterov, weight_decay=weight_decay)
    ref = torch.optim.Muon(
        [b], lr=0.02, momentum=0.9, nesterov=nesterov, weight_decay=weight_decay,
        adjust_lr_fn="match_rms_adamw",
    )  # fmt: skip
    for g in grads:
        a.grad, b.grad = g.clone(), g.clone()
        ours.step()
        ref.step()
        rel = float((a - b).detach().norm() / (b - w0).detach().norm())
        assert rel < 0.03, rel


def test_muon_first_step_closed_form() -> None:
    # Step 1 with Nesterov: buffer = g, update = g + mu * g, then NS and the RMS scale.
    w0 = torch.randn(32, 80, generator=_gen(6))
    g = torch.randn(32, 80, generator=_gen(7))
    w = nn.Parameter(w0.clone())
    w.grad = g.clone()
    impl.Muon([w], lr=0.05, momentum=0.9, nesterov=True, weight_decay=0.1).step()
    expected = w0.double() * (1 - 0.05 * 0.1) - 0.05 * 0.2 * math.sqrt(80) * _ns_reference(1.9 * g)
    torch.testing.assert_close(w.detach().double(), expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("shape", [(256, 64), (64, 256), (96, 96)])
def test_muon_update_rms_random_gradient(shape: tuple[int, int]) -> None:
    w = nn.Parameter(torch.zeros(*shape))
    opt = impl.Muon([w], lr=0.01)
    for t in range(3):
        before = w.detach().clone()
        w.grad = torch.randn(*shape, generator=_gen(20 + t))
        opt.step()
        rms = _rms(w.detach() - before) / 0.01
        assert 0.16 < rms < 0.215, rms  # 0.2 * RMS of the NS singular values (measured 0.17-0.19)


def test_split_muon_params_tinylm() -> None:
    model = impl.TinyLM()
    muon, adamw = impl.split_muon_params(model)
    names = {id(p): n for n, p in model.named_parameters()}
    muon_names = {names[id(p)] for p in muon}
    assert muon_names == {f"{m}.weight" for m in ("q", "k", "v", "o", "up", "down")}
    assert len(muon) + len(adamw) == len(list(model.parameters()))
    assert {id(p) for p in muon}.isdisjoint({id(p) for p in adamw})
    adamw_names = {names[id(p)] for p in adamw}
    assert {"tok_embed.weight", "pos_embed.weight", "head.weight", "up.bias"} <= adamw_names


def test_split_muon_params_other_model() -> None:
    model = nn.ModuleDict(
        {
            "embed_tokens": nn.Embedding(10, 8),
            "proj": nn.Linear(8, 8),
            "ln": nn.LayerNorm(8),
            "lm_head": nn.Linear(8, 10, bias=False),
        }
    )
    muon, adamw = impl.split_muon_params(model)
    assert [p.shape for p in muon] == [torch.Size([8, 8])]
    assert muon[0] is model["proj"].weight
    assert len(adamw) == 5


def test_build_optimizers() -> None:
    model = impl.TinyLM()
    opts = impl.build_optimizers(model, "muon", lr=1e-2, weight_decay=0.1)
    kinds = sorted(type(o).__name__ for o in opts)
    assert kinds == ["AdamW", "Muon"]
    n = sum(len(g["params"]) for o in opts for g in o.param_groups)
    assert n == len(list(model.parameters()))
    for o in opts:
        for g in o.param_groups:
            assert g["lr"] == 1e-2 and g["weight_decay"] == 0.1
    (only,) = impl.build_optimizers(model, "adamw", lr=1e-3)
    assert isinstance(only, torch.optim.AdamW)


def test_muon_update_rms_on_tinylm() -> None:
    torch.manual_seed(0)
    model = impl.TinyLM()
    xy = impl.sample_markov(impl.markov_chain(), 32, 32, _gen(1))
    logits = model(xy[:, :-1])
    F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xy[:, 1:].reshape(-1)).backward()
    muon, _ = impl.split_muon_params(model)
    before = [p.detach().clone() for p in muon]
    impl.Muon(muon, lr=1e-2).step()
    for p, b in zip(muon, before, strict=True):
        # Real gradients have a few tiny singular values that 5 steps do not lift into the
        # band, so the RMS is a bit under 0.2 (measured 0.16-0.18).
        assert 0.14 < _rms(p.detach() - b) / 1e-2 < 0.215


def test_muon_training_reduces_loss() -> None:
    losses = impl.train_tiny_lm("muon", steps=60, lr=1e-2)
    floor = impl.markov_entropy(impl.markov_chain())  # 1.87 nats, best possible
    assert losses[0] > 3.0  # about ln(32) = 3.47 at init
    final = sum(losses[-5:]) / 5
    assert final < floor + 0.15, (final, floor)


# =====================================================================================
# Part 2: muP
# =====================================================================================


def test_init_mlp_stds() -> None:
    width, base = 1024, 64
    for param, out_std in [("sp", 1 / math.sqrt(width)), ("mup", math.sqrt(base) / width)]:
        torch.manual_seed(0)
        mlp = impl.init_mlp_(impl.MLP(width), param, base_width=base)
        stds = {n: float(p.detach().std()) for n, p in mlp.named_parameters() if p.ndim == 2}
        assert stds["inp.weight"] == pytest.approx(1 / math.sqrt(16), rel=0.05)
        assert stds["hidden.weight"] == pytest.approx(1 / math.sqrt(width), rel=0.02)
        assert stds["out.weight"] == pytest.approx(out_std, rel=0.05)
        for lin in (mlp.inp, mlp.hidden, mlp.out):
            assert torch.all(lin.bias == 0)
    # At the base width muP and SP are the same model.
    torch.manual_seed(1)
    sp = impl.init_mlp_(impl.MLP(base), "sp", base_width=base)
    torch.manual_seed(1)
    mup = impl.init_mlp_(impl.MLP(base), "mup", base_width=base)
    for p, q in zip(sp.parameters(), mup.parameters(), strict=True):
        torch.testing.assert_close(p, q)


def test_mlp_param_groups() -> None:
    mlp = impl.MLP(512)
    lr_of = {}
    for g in impl.mlp_param_groups(mlp, 1e-2, "mup", base_width=64):
        for p in g["params"]:
            assert id(p) not in lr_of
            lr_of[id(p)] = g["lr"]
    assert len(lr_of) == len(list(mlp.parameters()))
    names = {n: lr_of[id(p)] for n, p in mlp.named_parameters()}
    assert names["hidden.weight"] == pytest.approx(1e-2 / 8)
    assert names["out.weight"] == pytest.approx(1e-2 / 8)
    for n in ("inp.weight", "inp.bias", "hidden.bias", "out.bias"):
        assert names[n] == pytest.approx(1e-2)
    sp_lrs = {g["lr"] for g in impl.mlp_param_groups(mlp, 1e-2, "sp", base_width=64)}
    assert sp_lrs == {1e-2}


def test_coord_check_mup_flat_sp_grows() -> None:
    widths = (64, 256, 1024)
    sp = impl.coord_check("sp", widths, lr=1e-2, steps=5)
    mup = impl.coord_check("mup", widths, lr=1e-2, steps=5)
    assert set(sp) == set(widths) and set(sp[64]) == {"hidden", "logits"}
    sp_ratio = sp[1024]["logits"] / sp[64]["logits"]
    mup_ratio = mup[1024]["logits"] / mup[64]["logits"]
    # Measured: SP about 4.0x, muP about 0.97x over a 16x width increase.
    assert sp_ratio > 2.5, sp_ratio
    assert 0.67 < mup_ratio < 1.5, mup_ratio
    mup_h = mup[1024]["hidden"] / mup[64]["hidden"]
    sp_h = sp[1024]["hidden"] / sp[64]["hidden"]
    assert mup_h < 1.3 and sp_h > mup_h + 0.2, (sp_h, mup_h)


def test_coord_check_measures_rms_after_training() -> None:
    # Independent check of what coord_check measures: the RMS of the post-ReLU hidden
    # output and of the logits, on the training inputs, after `steps` Adam steps.
    x, _ = impl.teacher_data()
    got = impl.coord_check("mup", (128,), lr=1e-2, steps=3)
    mlp, _ = impl.train_mlp(128, "mup", lr=1e-2, steps=3)
    with torch.no_grad():
        logits, h = mlp(x, return_hidden=True)
    assert got[128]["hidden"] == pytest.approx(_rms(h), rel=1e-5)
    assert got[128]["logits"] == pytest.approx(_rms(logits), rel=1e-5)


def test_lr_transfer_across_width() -> None:
    lrs = [2.0**k for k in range(-12, 0)]
    best = {}
    for param in ("sp", "mup"):
        for width in (64, 512):
            losses = impl.lr_sweep(param, width, lrs, steps=10)
            best[param, width] = int(np.argmin(losses))
    # muP: the best learning rate does not move (measured: index 7 at both widths).
    assert abs(best["mup", 64] - best["mup", 512]) <= 1, best
    # SP: it moves down by about 3 grid points (8x) for an 8x wider model.
    assert best["sp", 512] <= best["sp", 64] - 2, best


# =====================================================================================
# Part 3: IsoFLOP scaling
# =====================================================================================

TRUE_A = 0.28 / (0.34 + 0.28)


def test_parabola_argmin() -> None:
    x = np.linspace(-3.0, 5.0, 9)
    assert impl.parabola_argmin(x, 0.7 * (x - 1.25) ** 2 - 4.0) == pytest.approx(1.25)
    # Least squares, not 3-point interpolation: noise-free points away from the vertex.
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 10.0])
    assert impl.parabola_argmin(x, 2 * (x - 3.5) ** 2) == pytest.approx(3.5)
    with pytest.raises(ValueError):
        impl.parabola_argmin(x, -((x - 1.0) ** 2))


def test_fit_power_law() -> None:
    x = np.geomspace(1e18, 1e22, 6)
    k, a = impl.fit_power_law(x, 0.08 * x**0.47)
    assert a == pytest.approx(0.47, abs=1e-9)
    assert k == pytest.approx(0.08, rel=1e-6)


def test_isoflop_optima_match_brute_force() -> None:
    C, N, D, L = impl.make_isoflop_data(noise=0.0)
    budgets, n_opt = impl.isoflop_optima(C, N, L)
    assert list(budgets) == sorted(set(C.tolist()))
    for c, n in zip(budgets, n_opt, strict=True):
        grid = np.geomspace(1e5, 1e13, 200_001)
        true_n = grid[np.argmin(impl.chinchilla_loss(grid, c / (6 * grid), **impl.CHINCHILLA))]
        assert n / true_n == pytest.approx(1.0, abs=0.06)  # parabola bias measured ~3-4%


def test_isoflop_recovers_exponent() -> None:
    assert impl.compute_optimal_exponent(0.34, 0.28) == pytest.approx(TRUE_A)
    for noise, tol in [(0.0, 0.005), (0.003, 0.02)]:
        C, N, D, L = impl.make_isoflop_data(noise=noise, seed=0)
        _, a = impl.fit_power_law(*impl.isoflop_optima(C, N, L))
        assert abs(a - TRUE_A) < tol, (noise, a)


def test_fit_chinchilla_law_open_ended() -> None:
    # Any fitting method is fine; we check the recovered exponent and a held-out prediction.
    C, N, D, L = impl.make_isoflop_data(noise=0.003, seed=0)
    fit = impl.fit_chinchilla_law(N, D, L)
    assert set(fit) == {"E", "A", "B", "alpha", "beta"}
    a = fit["beta"] / (fit["alpha"] + fit["beta"])
    assert abs(a - TRUE_A) < 0.02, a
    n_big, d_big = np.array([3e10]), np.array(1e22 / (6 * 3e10))  # a 1e22-FLOP run
    pred = impl.chinchilla_loss(n_big, d_big, **fit)
    true = impl.chinchilla_loss(n_big, d_big, **impl.CHINCHILLA)
    assert float(pred[0]) == pytest.approx(float(true[0]), rel=0.01)


def test_fit_chinchilla_law_robust_to_outliers() -> None:
    # Four runs 8% too high (say, a loss spike). A squared-error fit is pulled to
    # E ~ 1.53, alpha ~ 0.30, beta ~ 0.24 (measured); the Huber fit is not.
    C, N, D, L = impl.make_isoflop_data(noise=0.003, seed=0)
    L = L.copy()
    L[[3, 14, 22, 30]] *= 1.08
    fit = impl.fit_chinchilla_law(N, D, L)
    assert fit["E"] == pytest.approx(1.69, abs=0.04), fit
    assert fit["alpha"] == pytest.approx(0.34, abs=0.02), fit
    assert fit["beta"] == pytest.approx(0.28, abs=0.015), fit
