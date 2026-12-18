from conftest import load_lab

impl = load_lab("l11_grpo")

import math  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

EOS = impl.EOS


# ---------- reward ----------


@pytest.mark.parametrize(
    ("target", "completion", "expected"),
    [
        (4, [1, 3, EOS, EOS, EOS, EOS], 1.0),
        (6, [3, 3, EOS], 1.0),
        (6, [1, 1, 1, 1, 1, 1], 0.0),  # sums to 6 but never stops: not well-formed
        (4, [2, 2], 0.0),
        (2, [2, EOS, 3, 3], 1.0),  # tokens after EOS are ignored
        (3, [EOS], 0.0),
        (3, [1, 1, EOS], 0.0),
        (5, [3, 3, EOS], 0.0),
    ],
)
def test_reward_fn(target: int, completion: list[int], expected: float) -> None:
    got = impl.reward_fn(target, completion)
    assert isinstance(got, float)
    assert got == expected


# ---------- advantages ----------


def test_group_advantages_hand_values() -> None:
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    std0 = math.sqrt(1 / 3)  # unbiased std of [1, 0, 0, 1]
    std1 = 0.5  # unbiased std of [1, 0, 0, 0]
    expected = torch.tensor(
        [
            [0.5 / (std0 + 1e-4), -0.5 / (std0 + 1e-4), -0.5 / (std0 + 1e-4), 0.5 / (std0 + 1e-4)],
            [
                0.75 / (std1 + 1e-4),
                -0.25 / (std1 + 1e-4),
                -0.25 / (std1 + 1e-4),
                -0.25 / (std1 + 1e-4),
            ],
        ]
    )
    torch.testing.assert_close(impl.group_advantages(r), expected)


def test_group_advantages_dr_grpo_is_centered_reward() -> None:
    r = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.2, 0.4, 0.6, 0.8]])
    expected = r - r.mean(1, keepdim=True)
    torch.testing.assert_close(impl.group_advantages(r, scale_by_std=False), expected)


def test_group_advantages_degenerate_groups_and_rows_independent() -> None:
    torch.manual_seed(0)
    r = torch.cat([torch.ones(1, 8), torch.zeros(1, 8), torch.rand(3, 8)])
    a = impl.group_advantages(r)
    assert torch.isfinite(a).all()
    torch.testing.assert_close(a[:2], torch.zeros(2, 8))
    torch.testing.assert_close(a.mean(1), torch.zeros(5), atol=1e-6, rtol=0)
    torch.testing.assert_close(impl.group_advantages(r[2:3]), a[2:3])


# ---------- KL ----------


def test_kl_k3_values() -> None:
    got = impl.kl_k3(torch.tensor([-1.0, -1.0, -2.0]), torch.tensor([-1.0, -2.0, -1.0]))
    expected = torch.tensor([0.0, math.exp(-1) + 1 - 1, math.exp(1) - 1 - 1])
    torch.testing.assert_close(got, expected)


def test_kl_k3_nonnegative_and_flat_at_ref() -> None:
    torch.manual_seed(1)
    logp = torch.randn(100) - 2
    assert (impl.kl_k3(logp, torch.randn(100) - 2) >= 0).all()
    x = logp.clone().requires_grad_(True)
    impl.kl_k3(x, logp).sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, torch.zeros(100))


def test_kl_k3_is_unbiased_estimate() -> None:
    """Averaged over tokens sampled from p, k3 estimates KL(p || q)."""
    g = torch.Generator().manual_seed(2)
    p = torch.tensor([0.5, 0.3, 0.15, 0.05])
    q = torch.tensor([0.25, 0.25, 0.25, 0.25])
    exact = (p * (p / q).log()).sum()
    idx = torch.multinomial(p, 200_000, replacement=True, generator=g)
    est = impl.kl_k3(p.log()[idx], q.log()[idx]).mean()
    assert est.item() == pytest.approx(exact.item(), rel=0.02)


# ---------- GRPO loss ----------


def _batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = torch.tensor([[1.0, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    adv = torch.tensor([1.0, -0.5, 2.0])
    logp = torch.log(torch.full((3, 6), 0.3))
    return logp, adv, mask


@pytest.mark.parametrize("loss_type", ["grpo", "dr_grpo"])
def test_grpo_loss_on_policy_value_and_grad(loss_type: str) -> None:
    logp0, adv, mask = _batch()
    logp = logp0.clone().requires_grad_(True)
    loss = impl.grpo_loss(logp, logp0, adv, mask, loss_type=loss_type)
    lens = mask.sum(-1)
    if loss_type == "grpo":
        expected = -adv.mean()
        grad = -(adv / lens)[:, None] * mask / 3
    else:
        expected = -(adv * lens).sum() / 18
        grad = -adv[:, None] * mask / 18
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    loss.backward()
    assert logp.grad is not None
    torch.testing.assert_close(logp.grad, grad)


@pytest.mark.parametrize(
    ("ratio", "adv", "clipped"),
    [(1.5, 1.0, True), (1.5, -1.0, False), (0.5, 1.0, False), (0.5, -1.0, True)],
)
def test_grpo_clipping(ratio: float, adv: float, clipped: bool) -> None:
    eps = 0.2
    logp_old = torch.tensor([[-1.0]])
    logp = (logp_old + math.log(ratio)).requires_grad_(True)
    loss = impl.grpo_loss(logp, logp_old, torch.tensor([adv]), torch.ones(1, 1), clip_eps=eps)
    used = min(max(ratio, 1 - eps), 1 + eps) if clipped else ratio
    assert loss.item() == pytest.approx(-used * adv, rel=1e-5)
    loss.backward()
    assert logp.grad is not None
    expected_grad = 0.0 if clipped else -adv * ratio
    assert logp.grad.item() == pytest.approx(expected_grad, abs=1e-6)


def test_grpo_kl_term() -> None:
    logp0, adv, mask = _batch()
    ref = logp0 - 0.3
    beta = 0.1
    no_kl = impl.grpo_loss(logp0, logp0, adv, mask)
    with_kl = impl.grpo_loss(logp0, logp0, adv, mask, beta=beta, logp_ref=ref)
    k3 = math.exp(-0.3) + 0.3 - 1  # same for every token
    assert (with_kl - no_kl).item() == pytest.approx(beta * k3, rel=1e-5)
    with pytest.raises(ValueError):
        impl.grpo_loss(logp0, logp0, adv, mask, beta=beta)


def test_grpo_masked_tokens_have_no_effect() -> None:
    logp0, adv, mask = _batch()
    noisy = logp0 + (1 - mask) * torch.randn(3, 6)
    for lt in ("grpo", "dr_grpo"):
        a = impl.grpo_loss(noisy, logp0, adv, mask, loss_type=lt)
        b = impl.grpo_loss(logp0, logp0, adv, mask, loss_type=lt)
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError):
        impl.grpo_loss(logp0, logp0, adv, mask, loss_type="nope")


def test_length_bias_grpo_vs_dr_grpo() -> None:
    """GRPO's 1/|o_i| gives each token of a short wrong answer a 3x larger push than
    each token of a 3x longer wrong answer; Dr. GRPO treats every token the same."""
    logp0 = torch.full((2, 6), -1.0)
    mask = torch.tensor([[1.0, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]])
    adv = torch.tensor([-1.0, -1.0])
    grads = {}
    for lt in ("grpo", "dr_grpo"):
        x = logp0.clone().requires_grad_(True)
        impl.grpo_loss(x, logp0, adv, mask, loss_type=lt).backward()
        assert x.grad is not None
        grads[lt] = x.grad
    assert grads["grpo"][0, 0].item() == pytest.approx(3 * grads["grpo"][1, 0].item())
    assert grads["dr_grpo"][0, 0].item() == pytest.approx(grads["dr_grpo"][1, 0].item())


# ---------- end-to-end ----------


@pytest.mark.parametrize(("loss_type", "beta"), [("grpo", 0.0), ("dr_grpo", 0.0), ("grpo", 0.04)])
def test_tiny_policy_learns_toy_task(loss_type: str, beta: float) -> None:
    torch.manual_seed(0)
    policy = impl.TinyPolicy()
    before = impl.success_rate(policy)
    history = impl.train_grpo(policy, steps=120, loss_type=loss_type, beta=beta, seed=0)
    after = impl.success_rate(policy)
    assert len(history) == 120
    assert before < 0.2
    assert after > 0.85, f"success rate only {after:.2f}"
    assert sum(history[-10:]) / 10 > sum(history[:3]) / 3 + 0.6


@pytest.mark.parametrize(("loss_type", "beta"), [("grpo", 0.0), ("dr_grpo", 0.04)])
def test_train_grpo_wiring(monkeypatch: pytest.MonkeyPatch, loss_type: str, beta: float) -> None:
    """Spy on the loop: contiguous groups, a fixed logp_old per batch, a frozen reference,
    std scaling only for GRPO, inner_steps updates per batch, and history = batch reward."""
    import copy
    import inspect

    torch.manual_seed(0)
    policy = impl.TinyPolicy()
    init = copy.deepcopy(policy)
    n_prompts, group_size, steps, inner = 8, 6, 3, 2
    samples, adv_calls, loss_calls = [], [], []
    orig_sample, orig_adv, orig_loss = (
        impl.sample_completions,
        impl.group_advantages,
        impl.grpo_loss,
    )

    def sample_spy(*args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        b = inspect.signature(orig_sample).bind(*args, **kwargs)
        tokens, mask = orig_sample(*args, **kwargs)
        samples.append((b.arguments["targets"].clone(), tokens.clone()))
        return tokens, mask

    def adv_spy(*args: object, **kwargs: object) -> torch.Tensor:
        b = inspect.signature(orig_adv).bind(*args, **kwargs)
        b.apply_defaults()
        adv_calls.append(b.arguments["scale_by_std"])
        return orig_adv(*args, **kwargs)

    def loss_spy(*args: object, **kwargs: object) -> torch.Tensor:
        b = inspect.signature(orig_loss).bind(*args, **kwargs)
        b.apply_defaults()
        a = b.arguments
        ref = a["logp_ref"]
        loss_calls.append(
            (a["logp"].detach().clone(), a["logp_old"], None if ref is None else ref.clone())
        )
        assert a["loss_type"] == loss_type and a["beta"] == beta
        return orig_loss(*args, **kwargs)

    monkeypatch.setattr(impl, "sample_completions", sample_spy)
    monkeypatch.setattr(impl, "group_advantages", adv_spy)
    monkeypatch.setattr(impl, "grpo_loss", loss_spy)
    history = impl.train_grpo(
        policy,
        steps=steps,
        n_prompts=n_prompts,
        group_size=group_size,
        inner_steps=inner,
        lr=0.05,
        beta=beta,
        loss_type=loss_type,
    )
    assert len(samples) == steps and len(loss_calls) == steps * inner
    assert adv_calls == [loss_type == "grpo"] * steps, "Dr. GRPO must not divide by the std"
    moved = []
    for s, (targets, tokens) in enumerate(samples):
        groups = targets.view(n_prompts, group_size)
        assert (groups == groups[:, :1]).all(), "each group must repeat one prompt contiguously"
        rewards = [impl.reward_fn(int(t), c.tolist()) for t, c in zip(targets, tokens, strict=True)]
        assert history[s] == pytest.approx(sum(rewards) / len(rewards))
        first_logp, logp_old, _ = loss_calls[s * inner]
        assert not logp_old.requires_grad
        torch.testing.assert_close(first_logp, logp_old)  # on-policy at the first inner step
        for k in range(1, inner):
            logp_k, old_k, _ = loss_calls[s * inner + k]
            assert old_k is logp_old or torch.equal(old_k, logp_old), "logp_old must stay fixed"
            moved.append(not torch.allclose(logp_k, logp_old))
        for k in range(inner):
            ref = loss_calls[s * inner + k][2]
            if beta == 0:
                continue
            assert ref is not None
            with torch.no_grad():
                expected = impl.completion_logprobs(init, targets, tokens)
            torch.testing.assert_close(ref, expected, msg="reference must be the initial policy")
    # A batch where every group is all-0 or all-1 has zero advantages and no gradient,
    # so require an update between inner steps somewhere, not at every step.
    assert any(moved), "the optimizer must update the policy between inner steps"
