from conftest import load_lab

impl = load_lab("l16_looped_transformer")

import copy  # noqa: E402
import math  # noqa: E402
from typing import Any  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def tiny(**kw: object) -> Any:
    base: dict[str, object] = dict(
        vocab_size=13, d_model=16, n_heads=2, n_prelude=1, n_core=2, n_coda=1
    )
    base.update(kw)
    return impl.LoopConfig(**base)


def reference_forward(model: Any, idx: torch.Tensor, r: int, detach_first: int = 0) -> torch.Tensor:
    """Prelude -> zeros/random state -> r x adapter+core with injection -> coda -> head."""
    x = model.embed(idx) + model.pos(torch.arange(idx.size(1)))
    for b in model.prelude:
        x = b(x)
    e = x
    s = torch.randn_like(e) * model.cfg.init_std
    for i in range(r):
        s = model.adapter(torch.cat([s, e], dim=-1))
        for b in model.core:
            s = b(s)
        if i < detach_first:
            s = s.detach()
    for b in model.coda:
        s = b(s)
    return model.lm_head(model.norm(s))


def test_core_step_is_adapter_then_core() -> None:
    torch.manual_seed(0)
    model = impl.LoopedLM(tiny())
    s, e = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    x = model.adapter(torch.cat([s, e], dim=-1))
    for b in model.core:
        x = b(x)
    torch.testing.assert_close(model.core_step(s, e), x)


@pytest.mark.parametrize("r", [1, 3])
@pytest.mark.parametrize("init_std", [0.0, 1.0])
def test_forward_matches_reference(r: int, init_std: float) -> None:
    torch.manual_seed(1)
    model = impl.LoopedLM(tiny(init_std=init_std))
    idx = torch.randint(13, (2, 7))
    torch.manual_seed(123)
    logits, loss = model(idx, num_loops=r)
    torch.manual_seed(123)
    expected = reference_forward(model, idx, r)
    assert loss is None
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)


def test_default_loops_and_loss() -> None:
    torch.manual_seed(2)
    model = impl.LoopedLM(tiny(init_std=0.0, mean_loops=3))
    idx, tgt = torch.randint(13, (2, 6)), torch.randint(13, (2, 6))
    logits, loss = model(idx, targets=tgt)
    torch.testing.assert_close(logits, reference_forward(model, idx, 3), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(loss, F.cross_entropy(logits.reshape(-1, 13), tgt.flatten()))


def test_loop_count_changes_compute_not_params() -> None:
    torch.manual_seed(3)
    model = impl.LoopedLM(tiny(init_std=0.0))
    idx = torch.randint(13, (1, 8))
    n_before = impl.n_params(model)
    a, _ = model(idx, num_loops=1)
    b, _ = model(idx, num_loops=6)
    assert a.shape == b.shape == (1, 8, 13)
    assert not torch.allclose(a, b)
    assert impl.n_params(model) == n_before


def test_causal_with_loops() -> None:
    torch.manual_seed(4)
    model = impl.LoopedLM(tiny(init_std=0.0))
    idx = torch.randint(13, (1, 9))
    idx2 = idx.clone()
    idx2[0, 5:] = (idx2[0, 5:] + 3) % 13
    torch.testing.assert_close(
        model(idx, num_loops=4)[0][:, :5], model(idx2, num_loops=4)[0][:, :5]
    )


@pytest.mark.parametrize("r", [1, 5])
def test_param_report_matches_real_unrolled_model(r: int) -> None:
    torch.manual_seed(5)
    cfg = tiny(n_core=3)
    model = impl.LoopedLM(cfg)
    rep = impl.param_report(model, r)
    unit = torch.nn.ModuleList([model.adapter, *model.core])
    unrolled = torch.nn.ModuleList(
        [model.embed, model.pos, *model.prelude, *model.coda, model.norm, model.lm_head]
        + [copy.deepcopy(unit) for _ in range(r)]
    )
    assert rep["looped"] == sum(p.numel() for p in model.parameters())
    assert rep["recurrent_unit"] == sum(p.numel() for p in unit.parameters())
    assert rep["unrolled"] == sum(p.numel() for p in unrolled.parameters())
    assert rep["effective_depth"] == 1 + 3 * r + 1


def test_truncated_backprop_gradients() -> None:
    torch.manual_seed(6)
    model = impl.LoopedLM(tiny(init_std=0.0))
    ref = copy.deepcopy(model)
    idx, tgt = torch.randint(13, (2, 6)), torch.randint(13, (2, 6))
    r, k = 5, 2

    _, loss = model(idx, num_loops=r, backprop_depth=k, targets=tgt)
    loss.backward()
    ref_logits = reference_forward(ref, idx, r, detach_first=r - k)
    F.cross_entropy(ref_logits.reshape(-1, 13), tgt.flatten()).backward()

    for (name, p), q in zip(model.named_parameters(), ref.parameters(), strict=True):
        assert p.grad is not None, f"{name} got no gradient"
        torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4, msg=name)
    # The prelude must still learn: e is injected into the last k steps.
    assert model.prelude[0].qkv.weight.grad.abs().sum() > 0


def test_truncation_changes_gradients_and_none_means_full() -> None:
    torch.manual_seed(7)
    model = impl.LoopedLM(tiny(init_std=0.0))
    idx, tgt = torch.randint(13, (2, 6)), torch.randint(13, (2, 6))

    def core_grad(k: int | None) -> torch.Tensor:
        model.zero_grad(set_to_none=True)
        _, loss = model(idx, num_loops=4, backprop_depth=k, targets=tgt)
        loss.backward()
        return model.adapter.weight.grad.clone()

    full, trunc1, k_big = core_grad(None), core_grad(1), core_grad(10)
    torch.testing.assert_close(full, k_big)
    assert not torch.allclose(full, trunc1)


def test_sample_num_loops_distribution() -> None:
    gen = torch.Generator().manual_seed(0)
    xs = [impl.sample_num_loops(4, gen) for _ in range(4000)]
    assert all(isinstance(x, int) and x >= 1 for x in xs)
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
    assert mean == pytest.approx(5.0, abs=0.2)  # E[r] = mean_loops + 1
    # Mixed Poisson: Var = rbar + rbar^2 (e^{sigma^2} - 1) ~ 8.5 > plain Poisson's 4.
    assert 7.0 < var < 10.5
    assert max(xs) >= 15  # heavy tail: some long loops during training


def test_training_and_variable_loops_at_inference() -> None:
    model, losses = impl.train(impl.LoopConfig(), steps=200, seed=0)
    assert len(losses) == 200 and all(math.isfinite(x) for x in losses)
    assert sum(losses[:3]) / 3 > 2.5
    assert sum(losses[-10:]) / 10 < 1.3
    ev = impl.loss_vs_loops(model, [1, 4, 8, 16, 32])
    assert all(math.isfinite(v) for v in ev.values())
    assert ev[4] < 1.3
    # Trained with random r, the state settles: many more loops than seen on average
    # neither help nor hurt much.
    assert abs(ev[32] - ev[8]) < 0.05 and abs(ev[16] - ev[8]) < 0.05


def test_train_samples_loops_and_truncates(monkeypatch: pytest.MonkeyPatch) -> None:
    sampled: list[int] = []
    calls: list[tuple[object, object]] = []
    real_sample, real_forward = impl.sample_num_loops, impl.LoopedLM.forward

    def spy_sample(*a: object, **kw: object) -> int:
        sampled.append(real_sample(*a, **kw))
        return sampled[-1]

    def spy_forward(self: object, idx: torch.Tensor, *a: object, **kw: object) -> object:
        names = ("num_loops", "backprop_depth", "targets")
        bound = dict(zip(names, a, strict=False)) | kw
        calls.append((bound.get("num_loops"), bound.get("backprop_depth")))
        return real_forward(self, idx, *a, **kw)

    monkeypatch.setattr(impl, "sample_num_loops", spy_sample)
    monkeypatch.setattr(impl.LoopedLM, "forward", spy_forward)
    impl.train(impl.LoopConfig(), steps=6, backprop_depth=3, seed=0)
    assert len(sampled) == 6
    assert calls == [(r, 3) for r in sampled]
