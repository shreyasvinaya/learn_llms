from conftest import load_lab

impl = load_lab("l04_tiny_gpt")

import math  # noqa: E402
from typing import Any  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def small_cfg(**kw: object) -> Any:
    base: dict[str, object] = dict(
        vocab_size=11,
        d_model=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=40,
        max_seq_len=16,
    )
    base.update(kw)
    return impl.GPTConfig(**base)


def test_rmsnorm_matches_torch() -> None:
    torch.manual_seed(0)
    mine = impl.RMSNorm(12, eps=1e-5)
    with torch.no_grad():
        mine.weight.copy_(torch.randn(12))
    ref = torch.nn.RMSNorm(12, eps=1e-5)
    with torch.no_grad():
        ref.weight.copy_(mine.weight)
    x = torch.randn(3, 5, 12) * 7 + 2
    torch.testing.assert_close(mine(x), ref(x), atol=1e-5, rtol=1e-5)


def test_rmsnorm_eps_inside_sqrt() -> None:
    # Small inputs make eps matter: 1/sqrt(mean(x^2) + eps), not 1/(rms + eps).
    x = torch.full((2, 4), 0.1)
    ref = torch.nn.RMSNorm(4, eps=0.05)
    torch.testing.assert_close(impl.RMSNorm(4, eps=0.05)(x), ref(x))


def test_rmsnorm_hand_value_and_no_mean_subtraction() -> None:
    norm = impl.RMSNorm(2, eps=0.0)
    # rms([3, 4]) = sqrt(12.5); a LayerNorm would give [-1, 1] instead.
    expected = torch.tensor([[3.0, 4.0]]) / math.sqrt(12.5)
    torch.testing.assert_close(norm(torch.tensor([[3.0, 4.0]])), expected)


def test_swiglu_formula() -> None:
    torch.manual_seed(1)
    mlp = impl.SwiGLU(8, 20)
    assert sum(p.numel() for p in mlp.parameters()) == 3 * 8 * 20
    x = torch.randn(2, 3, 8)
    a, b = x @ mlp.w_gate.weight.T, x @ mlp.w_up.weight.T
    expected = (a * torch.sigmoid(a) * b) @ mlp.w_down.weight.T
    torch.testing.assert_close(mlp(x), expected, atol=1e-6, rtol=1e-5)


def test_block_is_prenorm_residual() -> None:
    torch.manual_seed(2)
    cfg = small_cfg()
    block = impl.Block(cfg)
    with torch.no_grad():
        block.attn_norm.weight.uniform_(0.5, 1.5)
        block.mlp_norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(2, 7, cfg.d_model)
    h = x + block.attn(block.attn_norm(x))
    expected = h + block.mlp(block.mlp_norm(h))
    torch.testing.assert_close(block(x), expected)


def test_gpt_forward_composition_and_loss() -> None:
    torch.manual_seed(3)
    cfg = small_cfg()
    model = impl.GPT(cfg)
    idx = torch.randint(cfg.vocab_size, (2, 9))
    tgt = torch.randint(cfg.vocab_size, (2, 9))
    logits, loss = model(idx, tgt)
    assert logits.shape == (2, 9, cfg.vocab_size)
    x = model.embed(idx)
    for b in model.blocks:
        x = b(x)
    expected = model.lm_head(model.norm(x))
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(
        loss, F.cross_entropy(expected.reshape(-1, cfg.vocab_size), tgt.flatten())
    )
    assert model(idx)[1] is None
    # Fresh model: loss should be close to ln(V) (uniform predictions).
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.3


def test_gpt_is_causal() -> None:
    torch.manual_seed(4)
    model = impl.GPT(small_cfg())
    idx = torch.randint(11, (1, 10))
    idx2 = idx.clone()
    idx2[0, 6:] = (idx2[0, 6:] + 1) % 11
    torch.testing.assert_close(model(idx)[0][:, :6], model(idx2)[0][:, :6])


def test_tied_embeddings() -> None:
    model = impl.GPT(small_cfg(tie_embeddings=True))
    assert model.lm_head.weight is model.embed.weight


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"tie_embeddings": True},
        {"n_kv_heads": 1, "n_layers": 3},
        {"n_kv_heads": 4, "ffn_hidden": 64, "d_model": 32, "vocab_size": 50},
    ],
)
def test_count_parameters_matches_model(kw: dict) -> None:
    cfg = small_cfg(**kw)
    assert impl.count_parameters(cfg) == sum(p.numel() for p in impl.GPT(cfg).parameters())


def test_count_parameters_hand_value() -> None:
    # d=8, H=2 (h=4), H_kv=1, f=16, V=10, L=1:
    # attn 2*8*8 + 2*8*4 = 192; mlp 384; norms 16; embed 80; final norm 8; head 80.
    cfg = impl.GPTConfig(
        vocab_size=10, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1, ffn_hidden=16
    )
    assert impl.count_parameters(cfg) == 760


def test_cosine_lr_values() -> None:
    f = impl.cosine_lr
    assert f(0, 1.0, 0.1, 10, 110) == pytest.approx(0.1)
    assert f(9, 1.0, 0.1, 10, 110) == pytest.approx(1.0)
    assert f(10, 1.0, 0.1, 10, 110) == pytest.approx(1.0)
    assert f(60, 1.0, 0.1, 10, 110) == pytest.approx(0.55)
    assert f(35, 1.0, 0.0, 10, 110) == pytest.approx(0.5 * (1 + math.cos(math.pi * 0.25)))
    assert f(110, 1.0, 0.1, 10, 110) == pytest.approx(0.1)
    assert f(500, 1.0, 0.1, 10, 110) == pytest.approx(0.1)
    lrs = [f(s, 1.0, 0.1, 10, 110) for s in range(10, 111)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:], strict=False))


def test_wsd_lr_values() -> None:
    f = impl.wsd_lr
    assert f(0, 2.0, 0.0, 10, 100) == pytest.approx(0.2)
    assert f(10, 2.0, 0.0, 10, 100) == pytest.approx(2.0)
    assert f(79, 2.0, 0.0, 10, 100) == pytest.approx(2.0)
    assert f(80, 2.0, 0.0, 10, 100) == pytest.approx(2.0)
    assert f(90, 2.0, 0.0, 10, 100) == pytest.approx(1.0)
    assert f(95, 2.0, 0.2, 10, 100) == pytest.approx(0.65)
    assert f(100, 2.0, 0.2, 10, 100) == pytest.approx(0.2)
    assert f(70, 1.0, 0.0, 10, 100, decay_frac=0.5) == pytest.approx(0.6)


def test_adamw_step_matches_torch() -> None:
    torch.manual_seed(5)
    ref_params = [torch.randn(4, 3, requires_grad=True), torch.randn(5, requires_grad=True)]
    mine = [p.detach().clone() for p in ref_params]
    m = [torch.zeros_like(p) for p in mine]
    v = [torch.zeros_like(p) for p in mine]
    opt = torch.optim.AdamW(ref_params, lr=0.01, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.3)
    grad_scale = [1.0, 1e-6]  # tiny grads on the 2nd param: eps must sit outside the sqrt
    for t in range(1, 7):
        grads = [torch.randn_like(p) * t * c for p, c in zip(mine, grad_scale, strict=True)]
        for p, g in zip(ref_params, grads, strict=True):
            p.grad = g.clone()
        opt.step()
        impl.adamw_step(
            mine, grads, m, v, t, lr=0.01, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.3
        )
    for a, b in zip(mine, ref_params, strict=True):
        torch.testing.assert_close(a, b.detach(), atol=1e-6, rtol=1e-5)


def test_adamw_weight_decay_is_decoupled() -> None:
    # Zero gradient: Adam part is 0, only decay acts: p <- p * (1 - lr * wd) = 3.8.
    # (L2-in-the-gradient Adam would give 4 - lr * sign = 3.9.)
    p = [torch.full((3,), 4.0)]
    impl.adamw_step(
        p, [torch.zeros(3)], [torch.zeros(3)], [torch.zeros(3)], 1, lr=0.1, weight_decay=0.5
    )
    torch.testing.assert_close(p[0], torch.full((3,), 4.0 * 0.95))


@pytest.mark.parametrize("max_norm", [0.5, 1e3])
def test_clip_grad_norm_matches_torch(max_norm: float) -> None:
    torch.manual_seed(6)
    a = [torch.nn.Parameter(torch.randn(4, 4)), torch.nn.Parameter(torch.randn(3))]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    frozen = torch.nn.Parameter(torch.randn(2))  # grad is None: must be skipped
    for pa, pb in zip(a, b, strict=True):
        g = torch.randn_like(pa) * 3
        pa.grad, pb.grad = g.clone(), g.clone()
    norm = impl.clip_grad_norm([*a, frozen], max_norm)
    ref_norm = torch.nn.utils.clip_grad_norm_(b, max_norm)
    torch.testing.assert_close(torch.as_tensor(norm).float(), ref_norm)
    for pa, pb in zip(a, b, strict=True):
        torch.testing.assert_close(pa.grad, pb.grad)


def test_param_groups() -> None:
    model = impl.GPT(small_cfg(tie_embeddings=True))
    groups = impl.param_groups(model, 0.1)
    decay = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    no_decay = {id(p) for g in groups if g["weight_decay"] == 0 for p in g["params"]}
    assert not decay & no_decay
    all_params = list(model.parameters())
    assert decay | no_decay == {id(p) for p in all_params}
    assert sum(len(g["params"]) for g in groups) == len(all_params)  # tied weight listed once
    assert all(p.dim() >= 2 for p in all_params if id(p) in decay)
    assert all(p.dim() < 2 for p in all_params if id(p) in no_decay)
    assert id(model.norm.weight) in no_decay and id(model.embed.weight) in decay


@pytest.mark.parametrize("schedule", ["cosine", "wsd"])
def test_training_loss_drops(schedule: str) -> None:
    cfg = impl.GPTConfig()
    model, losses = impl.train(cfg, steps=150, schedule=schedule, seed=0)
    assert isinstance(model, impl.GPT) and len(losses) == 150
    assert cfg.vocab_size == len(set(impl.TEXT))
    assert all(math.isfinite(x) for x in losses)
    assert sum(losses[:5]) / 5 > 3.0  # starts near ln(V) ~ 3.6
    assert sum(losses[-10:]) / 10 < 1.0  # the tiny text is learned


def test_train_uses_schedule_and_clipping(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_lrs: list[list[float]] = []
    seen_clip: list[float] = []
    real_step, real_clip = torch.optim.AdamW.step, impl.clip_grad_norm

    def spy_step(self: torch.optim.AdamW, *a: object, **kw: object) -> object:
        seen_lrs.append([g["lr"] for g in self.param_groups])
        return real_step(self, *a, **kw)

    def spy_clip(params: object, max_norm: float) -> torch.Tensor:
        seen_clip.append(max_norm)
        return real_clip(params, max_norm)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy_step)
    monkeypatch.setattr(impl, "clip_grad_norm", spy_clip)
    steps, kw = 12, dict(max_lr=2e-3, min_lr=2e-4, warmup=3)
    impl.train(impl.GPTConfig(), steps=steps, schedule="wsd", max_grad_norm=0.7, **kw)
    expected = [
        impl.wsd_lr(s, kw["max_lr"], kw["min_lr"], kw["warmup"], steps) for s in range(steps)
    ]
    assert len(seen_lrs) == steps
    for lrs, want in zip(seen_lrs, expected, strict=True):
        assert lrs == pytest.approx([want] * len(lrs))
    assert seen_clip == [0.7] * steps
