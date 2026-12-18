from conftest import load_lab

impl = load_lab("l06_speculative_decoding")

import math  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402


def noisy_copy(model: "impl.BigramLM", seed: int, noise: float) -> "impl.BigramLM":
    """A draft that is close to (but not equal to) the target."""
    g = torch.Generator().manual_seed(seed)
    return impl.BigramLM(model.table + noise * torch.randn(model.table.shape, generator=g))


def context_free(probs: torch.Tensor) -> "impl.BigramLM":
    v = probs.shape[0]
    return impl.BigramLM(probs.log().expand(v, v).clone())


# ---------------------------------------------------------------- residual and alpha


def test_residual_distribution_hand_computed() -> None:
    p = torch.tensor([0.5, 0.3, 0.2])
    q = torch.tensor([0.2, 0.5, 0.3])
    assert torch.allclose(impl.residual_distribution(p, q), torch.tensor([1.0, 0, 0]))
    p = torch.tensor([0.4, 0.4, 0.2])
    q = torch.tensor([0.1, 0.3, 0.6])
    assert torch.allclose(impl.residual_distribution(p, q), torch.tensor([0.75, 0.25, 0.0]))


def test_residual_distribution_equal_inputs_is_valid() -> None:
    p = torch.tensor([0.25, 0.25, 0.5])
    r = impl.residual_distribution(p, p.clone())
    assert torch.isfinite(r).all() and torch.allclose(r.sum(), torch.tensor(1.0))


def test_residual_identity() -> None:
    """min(p, q) + (1 - alpha) * residual == p: the identity behind the proof."""
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        p = torch.rand(7, generator=g).softmax(0)
        q = (3 * torch.randn(7, generator=g)).softmax(0)
        alpha = impl.expected_acceptance_rate(p, q)
        lhs = torch.minimum(p, q) + (1 - alpha) * impl.residual_distribution(p, q)
        assert torch.allclose(lhs, p, atol=1e-6)


def test_expected_acceptance_rate() -> None:
    p = torch.tensor([0.5, 0.3, 0.2])
    q = torch.tensor([0.2, 0.5, 0.3])
    assert math.isclose(float(impl.expected_acceptance_rate(p, q)), 0.7, rel_tol=1e-6)
    assert math.isclose(float(impl.expected_acceptance_rate(p, p)), 1.0, rel_tol=1e-6)
    disjoint = impl.expected_acceptance_rate(torch.tensor([1.0, 0]), torch.tensor([0, 1.0]))
    assert float(disjoint) == 0.0
    # batched, and equal to 1 - total variation distance
    ps, qs = torch.rand(4, 9).softmax(-1), torch.rand(4, 9).softmax(-1)
    tv = 0.5 * (ps - qs).abs().sum(-1)
    assert torch.allclose(impl.expected_acceptance_rate(ps, qs), 1 - tv, atol=1e-6)


def test_expected_tokens_per_step() -> None:
    assert math.isclose(impl.expected_tokens_per_step(0.7, 3), (1 - 0.7**4) / 0.3)
    assert math.isclose(impl.expected_tokens_per_step(0.8, 4), 3.3616, rel_tol=1e-9)
    assert impl.expected_tokens_per_step(0.0, 5) == 1.0
    assert impl.expected_tokens_per_step(1.0, 5) == 6.0
    assert math.isclose(impl.expected_tokens_per_step(0.5, 1), 1.5)


# ---------------------------------------------------------------- rejection rule


def test_rejection_sample_accepts_all_when_p_equals_q() -> None:
    g = torch.Generator().manual_seed(0)
    probs = torch.full((4, 5), 0.2)
    drafts = torch.tensor([3, 1, 4])
    tokens, n = impl.rejection_sample(probs, probs[:3], drafts, g)
    assert n == 3 and tokens.shape == (4,) and torch.equal(tokens[:3], drafts)


def test_rejection_sample_rejects_impossible_token_and_resamples_residual() -> None:
    g = torch.Generator().manual_seed(0)
    p = torch.tensor([[0.0, 0.5, 0.5], [1 / 3] * 3])
    q = torch.tensor([[0.8, 0.2, 0.0]])
    for _ in range(50):
        tokens, n = impl.rejection_sample(p, q, torch.tensor([0]), g)
        assert n == 0 and tokens.shape == (1,)
        # residual = norm(max(0, p - q)) = [0, 0.3, 0.5] / 0.8 -> never token 0
        assert tokens.item() in (1, 2)


def test_rejection_sample_stops_at_first_rejection() -> None:
    g = torch.Generator().manual_seed(0)
    p = torch.tensor([[0.5, 0.5], [1.0, 0.0], [0.5, 0.5]])
    q = torch.tensor([[0.5, 0.5], [0.0, 1.0]])
    tokens, n = impl.rejection_sample(p, q, torch.tensor([1, 1]), g)
    assert n == 1 and tokens.tolist() == [1, 0]


def test_rejection_sample_first_token_has_target_distribution() -> None:
    g = torch.Generator().manual_seed(1)
    p = torch.tensor([[0.1, 0.4, 0.2, 0.25, 0.05], [0.2] * 5])
    q = torch.tensor([[0.3, 0.1, 0.1, 0.1, 0.4]])
    n_trials = 20_000
    counts = torch.zeros(5)
    accepted = 0
    for _ in range(n_trials):
        d = torch.multinomial(q[0], 1, generator=g)
        tokens, n = impl.rejection_sample(p, q, d, g)
        counts[tokens[0]] += 1
        accepted += n
    assert torch.allclose(counts / n_trials, p[0], atol=0.012), counts / n_trials
    alpha = float(impl.expected_acceptance_rate(p[0], q[0]))  # 0.45
    assert abs(accepted / n_trials - alpha) < 0.015


# ---------------------------------------------------------------- full loop


@pytest.mark.parametrize("gamma", [1, 3, 6])
def test_greedy_speculative_equals_target_greedy(gamma: int) -> None:
    target = impl.random_bigram(32, seed=0)
    draft = noisy_copy(target, seed=1, noise=1.5)
    for start in range(4):
        prompt = torch.tensor([start, 7])
        ref = impl.autoregressive_generate(target, prompt, 40, temperature=0.0)
        out, stats = impl.speculative_generate(target, draft, prompt, 40, gamma, 0.0)
        assert out.shape == (42,)
        assert torch.equal(out, ref)
        assert 0 < stats.acceptance_rate < 1, "noisy draft should be partly accepted"


def test_identical_draft_accepts_everything() -> None:
    target = impl.random_bigram(16, seed=2)
    draft = impl.BigramLM(target.table.clone())
    g = torch.Generator().manual_seed(0)
    out, stats = impl.speculative_generate(target, draft, torch.tensor([0]), 50, 4, 1.0, g)
    assert out.shape == (51,)
    assert stats.acceptance_rate == 1.0 and stats.rejected == 0
    assert stats.steps == math.ceil(50 / 5) == target.calls
    assert stats.drafted == 4 * stats.steps and stats.tokens_per_step == 5.0


def test_target_called_once_per_step_and_counters_consistent() -> None:
    target = impl.random_bigram(16, seed=3)
    draft = noisy_copy(target, seed=4, noise=1.0)
    g = torch.Generator().manual_seed(0)
    _, stats = impl.speculative_generate(target, draft, torch.tensor([1]), 60, 3, 1.0, g)
    assert target.calls == stats.steps
    assert draft.calls == 3 * stats.steps
    assert stats.generated == stats.accepted + stats.steps
    assert stats.generated >= 60


def test_joint_output_distribution_matches_target() -> None:
    v = 4
    target = impl.random_bigram(v, seed=5, scale=1.0)
    draft = impl.random_bigram(v, seed=6, scale=1.0)
    pt = target.table.softmax(-1)
    exact = (pt[0][:, None] * pt).flatten()  # P(a, b | prompt=[0])
    g = torch.Generator().manual_seed(0)
    n_trials = 10_000
    counts = torch.zeros(v * v)
    for _ in range(n_trials):
        out, _ = impl.speculative_generate(target, draft, torch.tensor([0]), 2, 2, 1.0, g)
        counts[out[1] * v + out[2]] += 1
    emp = counts / n_trials
    tv = 0.5 * (emp - exact).abs().sum()
    assert tv < 0.03, (tv, emp, exact)


def test_measured_acceptance_matches_theory() -> None:
    probs_p = torch.tensor([0.4, 0.3, 0.2, 0.1])
    probs_q = torch.tensor([0.25, 0.25, 0.25, 0.25])
    alpha = float(impl.expected_acceptance_rate(probs_p, probs_q))  # 0.8
    target, draft = context_free(probs_p), context_free(probs_q)
    g = torch.Generator().manual_seed(0)
    gamma = 4
    _, stats = impl.speculative_generate(target, draft, torch.tensor([0]), 6000, gamma, 1.0, g)
    assert abs(stats.acceptance_rate - alpha) < 0.02
    expected = impl.expected_tokens_per_step(alpha, gamma)
    assert abs(stats.tokens_per_step - expected) / expected < 0.05


def test_temperature_changes_distribution_consistently() -> None:
    """At temperature 0.5, the first sampled token follows softmax(logits / 0.5)."""
    target = impl.random_bigram(5, seed=7, scale=1.0)
    draft = impl.random_bigram(5, seed=8, scale=1.0)
    g = torch.Generator().manual_seed(0)
    n_trials = 8000
    counts = torch.zeros(5)
    for _ in range(n_trials):
        out, _ = impl.speculative_generate(target, draft, torch.tensor([2]), 1, 2, 0.5, g)
        counts[out[1]] += 1
    exact = (target.table[2] / 0.5).softmax(-1)
    assert torch.allclose(counts / n_trials, exact, atol=0.02)
