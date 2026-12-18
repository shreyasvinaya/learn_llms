from conftest import load_lab

impl = load_lab("l10_dpo")

import math  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

IGNORE = -100


def _t(*xs: float) -> torch.Tensor:
    return torch.tensor(xs, dtype=torch.float64)


# ---------- sequence log-probs ----------


def test_sequence_logprobs_matches_loop() -> None:
    torch.manual_seed(0)
    logits = torch.randn(3, 7, 13, dtype=torch.float64)
    labels = torch.randint(0, 13, (3, 7))
    labels[0, :3] = IGNORE  # prompt
    labels[1, :5] = IGNORE
    labels[2, :2] = IGNORE
    labels[2, -2:] = IGNORE  # right padding
    logp = logits.log_softmax(-1)
    expected = torch.zeros(3, dtype=torch.float64)
    counts = torch.zeros(3, dtype=torch.float64)
    for b in range(3):
        for t in range(1, 7):
            if labels[b, t] != IGNORE:
                expected[b] += logp[b, t - 1, labels[b, t]]
                counts[b] += 1
    torch.testing.assert_close(impl.sequence_logprobs(logits, labels), expected)
    torch.testing.assert_close(
        impl.sequence_logprobs(logits, labels, average=True), expected / counts
    )


def test_sequence_logprobs_equals_negative_cross_entropy() -> None:
    torch.manual_seed(1)
    logits = torch.randn(2, 9, 5)
    labels = torch.randint(0, 5, (2, 9))
    labels[:, :4] = IGNORE
    ce = F.cross_entropy(
        logits[:, :-1].transpose(1, 2), labels[:, 1:], ignore_index=IGNORE, reduction="none"
    )
    torch.testing.assert_close(impl.sequence_logprobs(logits, labels), -ce.sum(-1))


def test_sequence_logprobs_no_grad_to_prompt_positions() -> None:
    torch.manual_seed(2)
    logits = torch.randn(1, 6, 4, requires_grad=True)
    labels = torch.tensor([[IGNORE, IGNORE, IGNORE, 1, 2, IGNORE]])
    impl.sequence_logprobs(logits, labels).sum().backward()
    assert logits.grad is not None
    used = (logits.grad[0].abs().sum(-1) > 0).tolist()
    assert used == [False, False, True, True, False, False]


def test_sequence_logprobs_stable_for_large_logits() -> None:
    """log(softmax(x)) underflows to -inf here; log_softmax stays exact."""
    logits = torch.tensor([[[0.0, -1000.0], [0.0, 0.0]]])
    got = impl.sequence_logprobs(logits, torch.tensor([[IGNORE, 1]]))
    assert torch.isfinite(got).all()
    assert got.item() == pytest.approx(-1000.0, rel=1e-6)


# ---------- DPO ----------


def test_dpo_equal_policy_and_ref_is_log2() -> None:
    lp = _t(-3.0, -10.0, -1.5)
    loss, rc, rr = impl.dpo_loss(lp, lp - 1, lp, lp - 1, beta=0.3)
    assert loss.item() == pytest.approx(math.log(2))
    torch.testing.assert_close(rc, torch.zeros(3, dtype=torch.float64))
    torch.testing.assert_close(rr, torch.zeros(3, dtype=torch.float64))


def test_dpo_hand_value() -> None:
    # chosen log-ratio = -1 - (-1.5) = 0.5, rejected = -2 - (-1.5) = -0.5
    # h = 0.5 * (0.5 - (-0.5)) = 0.5 ; loss = log(1 + e^-0.5)
    loss, rc, rr = impl.dpo_loss(_t(-1.0), _t(-2.0), _t(-1.5), _t(-1.5), beta=0.5)
    assert loss.item() == pytest.approx(math.log1p(math.exp(-0.5)), rel=1e-9)
    assert rc.item() == pytest.approx(0.25)
    assert rr.item() == pytest.approx(-0.25)


def test_dpo_label_smoothing_hand_value() -> None:
    loss, _, _ = impl.dpo_loss(
        _t(-1.0), _t(-2.0), _t(-1.5), _t(-1.5), beta=0.5, label_smoothing=0.1
    )
    expected = 0.9 * math.log1p(math.exp(-0.5)) + 0.1 * math.log1p(math.exp(0.5))
    assert loss.item() == pytest.approx(expected, rel=1e-9)


def test_dpo_batch_mean_and_ref_symmetry() -> None:
    torch.manual_seed(3)
    pc, pr, rc, rr = (torch.randn(8, dtype=torch.float64) * 3 for _ in range(4))
    loss, _, _ = impl.dpo_loss(pc, pr, rc, rr, beta=0.2)
    h = 0.2 * ((pc - rc) - (pr - rr))
    torch.testing.assert_close(loss, F.softplus(-h).mean())
    # Swapping chosen and rejected flips the sign of h.
    loss_swapped, _, _ = impl.dpo_loss(pr, pc, rr, rc, beta=0.2)
    torch.testing.assert_close(loss_swapped, F.softplus(h).mean())


def test_dpo_gradient_formula() -> None:
    """Rafailov et al., Section 4 (unnumbered): grad weight = beta * sigmoid(r_rej - r_chosen)."""
    torch.manual_seed(4)
    b, beta = 5, 0.7
    pc = torch.randn(b, dtype=torch.float64, requires_grad=True)
    pr = torch.randn(b, dtype=torch.float64, requires_grad=True)
    rc, rr = torch.randn(b, dtype=torch.float64), torch.randn(b, dtype=torch.float64)
    loss, chosen_r, rejected_r = impl.dpo_loss(pc, pr, rc, rr, beta=beta)
    assert not chosen_r.requires_grad and not rejected_r.requires_grad
    loss.backward()
    w = beta * torch.sigmoid(rejected_r - chosen_r) / b
    torch.testing.assert_close(pc.grad, -w)
    torch.testing.assert_close(pr.grad, w)


def test_dpo_finite_difference() -> None:
    torch.manual_seed(5)
    args = [torch.randn(3, dtype=torch.float64) for _ in range(4)]
    args[0].requires_grad_(True)
    loss, _, _ = impl.dpo_loss(*args, beta=0.4, label_smoothing=0.2)
    (g,) = torch.autograd.grad(loss, args[0])
    eps = 1e-6
    for i in range(3):
        up = args[0].detach().clone()
        dn = args[0].detach().clone()
        up[i] += eps
        dn[i] -= eps
        fd = (
            impl.dpo_loss(up, *args[1:], beta=0.4, label_smoothing=0.2)[0]
            - impl.dpo_loss(dn, *args[1:], beta=0.4, label_smoothing=0.2)[0]
        ) / (2 * eps)
        assert g[i].item() == pytest.approx(fd.item(), rel=1e-5, abs=1e-9)


def test_beta_effect_on_loss_and_gradient() -> None:
    """For a fixed positive log-ratio margin m, larger beta lowers the loss and the gradient
    with respect to m is beta * sigmoid(-beta * m)."""
    m = 2.0
    prev = math.inf
    for beta in (0.05, 0.1, 0.5, 1.0):
        pc = _t(m / 2).requires_grad_(True)
        loss, _, _ = impl.dpo_loss(pc, _t(-m / 2), _t(0.0), _t(0.0), beta=beta)
        loss.backward()
        assert loss.item() < prev
        prev = loss.item()
        assert pc.grad is not None
        assert -pc.grad.item() == pytest.approx(beta / (1 + math.exp(beta * m)), rel=1e-9)


@pytest.mark.parametrize("beta", [0.1, 0.5])
def test_cdpo_optimum_depends_on_beta(beta: float) -> None:
    """With label smoothing eps, the loss is minimized at h* = log((1-eps)/eps), so the
    policy's log-ratio margin settles at h*/beta: larger beta means less drift from ref."""
    eps = 0.1
    margin = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([margin], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")
    zero = _t(0.0)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss, _, _ = impl.dpo_loss(margin, zero, zero, zero, beta=beta, label_smoothing=eps)
        loss.backward()
        return loss

    opt.step(closure)
    assert margin.item() == pytest.approx(math.log((1 - eps) / eps) / beta, rel=1e-4)


def test_dpo_trains_tiny_policy() -> None:
    """End to end: sequence_logprobs + dpo_loss move a tiny policy toward chosen answers."""
    torch.manual_seed(6)
    vocab, seq, n = 6, 5, 16
    prompt_len = 2
    table_ref = torch.randn(seq, vocab)
    table = torch.nn.Parameter(table_ref.clone())

    def logits_of(tab: torch.Tensor, batch: int) -> torch.Tensor:
        return tab.unsqueeze(0).expand(batch, seq, vocab)

    chosen = torch.randint(0, vocab, (n, seq))
    rejected = torch.randint(0, vocab, (n, seq))
    chosen[:, :prompt_len] = IGNORE
    rejected[:, :prompt_len] = IGNORE
    with torch.no_grad():
        ref_c = impl.sequence_logprobs(logits_of(table_ref, n), chosen)
        ref_r = impl.sequence_logprobs(logits_of(table_ref, n), rejected)
    opt = torch.optim.Adam([table], lr=0.05)
    for _ in range(150):
        pc = impl.sequence_logprobs(logits_of(table, n), chosen)
        pr = impl.sequence_logprobs(logits_of(table, n), rejected)
        loss, rc, rr = impl.dpo_loss(pc, pr, ref_c, ref_r, beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5
    assert impl.reward_accuracy(rc, rr) > 0.8
    assert rc.mean() > rr.mean()


# ---------- Bradley-Terry reward model ----------


def test_bradley_terry_matches_bce() -> None:
    torch.manual_seed(7)
    rw, rl = torch.randn(10), torch.randn(10)
    expected = F.binary_cross_entropy_with_logits(rw - rl, torch.ones(10))
    torch.testing.assert_close(impl.bradley_terry_loss(rw, rl), expected)


def test_bradley_terry_hand_values_and_margin() -> None:
    assert impl.bradley_terry_loss(_t(0.0), _t(0.0)).item() == pytest.approx(math.log(2))
    assert impl.bradley_terry_loss(_t(2.0), _t(1.0)).item() == pytest.approx(
        math.log1p(math.exp(-1.0))
    )
    # Margin 1 turns a gap of 2 into an effective gap of 1.
    got = impl.bradley_terry_loss(_t(3.0), _t(1.0), margin=_t(1.0)).item()
    assert got == pytest.approx(math.log1p(math.exp(-1.0)))
    # Only the difference matters.
    a = impl.bradley_terry_loss(_t(5.0, -1.0), _t(4.0, -3.0))
    b = impl.bradley_terry_loss(_t(105.0, 99.0), _t(104.0, 97.0))
    torch.testing.assert_close(a, b)


def test_bradley_terry_reward_model_learns() -> None:
    """A linear reward model recovers the direction of a hidden true reward."""
    torch.manual_seed(8)
    d, n = 8, 512
    w_true = torch.randn(d)
    xa, xb = torch.randn(n, d), torch.randn(n, d)
    a_wins = torch.rand(n) < torch.sigmoid(xa @ w_true - xb @ w_true)  # BT-sampled labels
    chosen = torch.where(a_wins[:, None], xa, xb)
    rejected = torch.where(a_wins[:, None], xb, xa)
    w = torch.zeros(d, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    for _ in range(300):
        loss = impl.bradley_terry_loss(chosen @ w, rejected @ w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    cos = F.cosine_similarity(w.detach(), w_true, dim=0)
    assert cos > 0.9
    assert impl.reward_accuracy(chosen @ w, rejected @ w) > 0.7
