from conftest import load_lab

impl = load_lab("l08_lora")

import pytest  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402


def _randomize_b(layer: nn.Module, seed: int = 1) -> None:
    g = torch.Generator().manual_seed(seed)
    lora_b = layer.lora_B
    assert isinstance(lora_b, torch.Tensor)
    with torch.no_grad():
        lora_b.copy_(torch.randn(lora_b.shape, generator=g))


class Block(nn.Module):
    """A toy attention-ish block with names like a real transformer."""

    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, v = self.q_proj(x), self.v_proj(x)
        att = torch.softmax(q @ x.transpose(-1, -2) / x.shape[-1] ** 0.5, dim=-1)
        return self.norm(x + self.o_proj(att @ v))


class Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(16, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def test_shapes_scaling_and_init() -> None:
    torch.manual_seed(0)
    base = nn.Linear(12, 7)
    layer = impl.LoRALinear(base, r=3, alpha=6.0)
    assert tuple(layer.lora_A.shape) == (3, 12)
    assert tuple(layer.lora_B.shape) == (7, 3)
    assert layer.scaling == pytest.approx(2.0)
    assert torch.count_nonzero(layer.lora_B) == 0
    assert layer.lora_A.abs().sum() > 0, "A must be random, not zero"
    # Kaiming-uniform with a=sqrt(5) gives bound 1/sqrt(fan_in).
    assert layer.lora_A.abs().max() <= 1 / 12**0.5 + 1e-6


def test_base_frozen_and_lora_trainable() -> None:
    torch.manual_seed(0)
    layer = impl.LoRALinear(nn.Linear(8, 8), r=2, alpha=4.0)
    assert not layer.base.weight.requires_grad
    assert not layer.base.bias.requires_grad
    assert layer.lora_A.requires_grad and layer.lora_B.requires_grad
    trainable = {n for n, p in layer.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A", "lora_B"}


def test_output_equals_base_at_init() -> None:
    torch.manual_seed(0)
    base = nn.Linear(10, 6)
    x = torch.randn(4, 5, 10)
    expected = base(x)
    layer = impl.LoRALinear(base, r=4, alpha=16.0)
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)


def test_init_gradients_only_reach_b() -> None:
    torch.manual_seed(0)
    layer = impl.LoRALinear(nn.Linear(6, 5), r=2, alpha=2.0)
    layer(torch.randn(3, 6)).pow(2).sum().backward()
    assert layer.base.weight.grad is None
    assert layer.lora_B.grad is not None and layer.lora_B.grad.abs().sum() > 0
    # B = 0 so dL/dA = B^T (...) = 0 on the first step.
    assert layer.lora_A.grad is not None
    torch.testing.assert_close(layer.lora_A.grad, torch.zeros_like(layer.lora_A))


@pytest.mark.parametrize(("r", "alpha"), [(4, 8.0), (4, 16.0), (8, 8.0)])
def test_forward_matches_formula(r: int, alpha: float) -> None:
    torch.manual_seed(0)
    base = nn.Linear(9, 5)
    layer = impl.LoRALinear(base, r=r, alpha=alpha)
    _randomize_b(layer)
    x = torch.randn(2, 3, 9)
    w = base.weight + (alpha / r) * layer.lora_B @ layer.lora_A
    expected = x @ w.T + base.bias
    torch.testing.assert_close(layer(x), expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(layer.delta_weight(), (alpha / r) * layer.lora_B @ layer.lora_A)


def test_dropout_only_on_lora_branch() -> None:
    torch.manual_seed(0)
    base = nn.Linear(16, 4)
    x = torch.randn(64, 16)
    layer = impl.LoRALinear(base, r=2, alpha=2.0, dropout=0.5)
    layer.train()
    # B = 0: the branch is zero, so the output must equal base(x) even in train mode.
    torch.testing.assert_close(layer(x), base(x))
    _randomize_b(layer)
    layer.eval()
    expected = base(x) + layer.scaling * x @ layer.lora_A.T @ layer.lora_B.T
    torch.testing.assert_close(layer(x), expected, rtol=1e-5, atol=1e-5)
    layer.train()
    assert not torch.allclose(layer(x), expected), "dropout should act in train mode"


@pytest.mark.parametrize("bias", [True, False])
def test_merge_matches_unmerged(bias: bool) -> None:
    torch.manual_seed(0)
    base = nn.Linear(11, 7, bias=bias)
    layer = impl.LoRALinear(base, r=3, alpha=5.0)
    _randomize_b(layer)
    x = torch.randn(4, 11)
    merged = layer.merge()
    assert type(merged) is nn.Linear
    assert (merged.bias is None) == (not bias)
    assert not any(p.requires_grad for p in merged.parameters()), "merged layer must be frozen"
    torch.testing.assert_close(merged(x), layer(x), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(merged.weight, base.weight + (5.0 / 3) * layer.lora_B @ layer.lora_A)
    if bias:
        torch.testing.assert_close(merged.bias, base.bias)


def test_apply_lora_targets_and_param_count() -> None:
    torch.manual_seed(0)
    model = Toy()
    x = torch.randn(2, 6, 16)
    before = model(x).detach()
    total_before = sum(p.numel() for p in model.parameters())
    impl.apply_lora(model, ["q_proj", "v_proj"], r=4, alpha=8.0)
    wrapped = [n for n, m in model.named_modules() if isinstance(m, impl.LoRALinear)]
    assert sorted(wrapped) == sorted(
        f"layers.{i}.{p}" for i in range(2) for p in ("q_proj", "v_proj")
    )
    assert isinstance(model.layers[0].o_proj, nn.Linear)
    assert isinstance(model.head, nn.Linear)
    trainable, total = impl.count_parameters(model)
    assert trainable == 4 * 4 * (16 + 16)
    assert total == total_before + trainable
    torch.testing.assert_close(model(x), before, rtol=0, atol=0)
    # Match whole short names, not substrings: "proj" is not "q_proj".
    other = impl.apply_lora(Toy(), ["proj"], r=4, alpha=8.0)
    assert not any(isinstance(m, impl.LoRALinear) for m in other.modules())


def test_train_then_merge_round_trip() -> None:
    torch.manual_seed(0)
    model = Toy()
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    impl.apply_lora(model, ["q_proj", "v_proj", "o_proj"], r=2, alpha=4.0)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x, y = torch.randn(8, 6, 16), torch.randint(0, 5, (8, 6))
    losses = []
    for _ in range(30):
        loss = nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.05
    # Base weights untouched.
    for name, mod in model.named_modules():
        if isinstance(mod, impl.LoRALinear):
            torch.testing.assert_close(mod.base.weight, snapshot[f"{name}.weight"])
    model.eval()
    out = model(x).detach()
    impl.merge_lora(model)
    assert not any(isinstance(m, impl.LoRALinear) for m in model.modules())
    torch.testing.assert_close(model(x), out, rtol=1e-5, atol=1e-5)
    # Merged model has the original parameter names and shapes.
    assert {k: v.shape for k, v in model.state_dict().items()} == {
        k: v.shape for k, v in snapshot.items()
    }


def test_lora_recovers_low_rank_update() -> None:
    torch.manual_seed(0)
    d_in, d_out, r = 20, 12, 2
    base = nn.Linear(d_in, d_out)
    true_delta = torch.randn(d_out, r) @ torch.randn(r, d_in) * 0.3
    layer = impl.LoRALinear(base, r=r, alpha=float(r))
    opt = torch.optim.Adam([layer.lora_A, layer.lora_B], lr=3e-2)
    x = torch.randn(256, d_in)
    target = (x @ (base.weight + true_delta).T + base.bias).detach()
    for _ in range(400):
        loss = (layer(x) - target).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 1e-3
    err = (layer.delta_weight() - true_delta).norm() / true_delta.norm()
    assert err < 0.05
