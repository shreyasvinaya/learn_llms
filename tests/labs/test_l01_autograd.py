from conftest import load_lab

impl = load_lab("l01_autograd")

import math  # noqa: E402
from collections.abc import Callable  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

Value = impl.Value


def tensors(*xs: float) -> list[torch.Tensor]:
    return [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in xs]


def assert_close(a: float, b: float, tol: float = 1e-9) -> None:
    assert a == pytest.approx(b, rel=tol, abs=tol)


# ---- each primitive against hand-computed derivatives ----


@pytest.mark.parametrize(
    ("fn", "x", "y", "dydx"),
    [
        (lambda v: v + 3.0, 2.0, 5.0, 1.0),
        (lambda v: v * 3.0, 2.0, 6.0, 3.0),
        (lambda v: v**3, 2.0, 8.0, 12.0),
        (lambda v: v**-1, 2.0, 0.5, -0.25),
        (lambda v: v**0.5, 4.0, 2.0, 0.25),
        (lambda v: v.tanh(), 0.5, math.tanh(0.5), 1 - math.tanh(0.5) ** 2),
        (lambda v: v.relu(), 1.5, 1.5, 1.0),
        (lambda v: v.relu(), -1.5, 0.0, 0.0),
        (lambda v: v.relu(), 0.0, 0.0, 0.0),
        (lambda v: v.exp(), 0.7, math.exp(0.7), math.exp(0.7)),
        (lambda v: v.log(), 2.5, math.log(2.5), 0.4),
    ],
)
def test_primitive(
    fn: Callable[["impl.Value"], "impl.Value"], x: float, y: float, dydx: float
) -> None:
    v = Value(x)
    out = fn(v)
    out.backward()
    assert_close(out.data, y)
    assert_close(v.grad, dydx)
    assert_close(out.grad, 1.0)


def test_mul_and_add_both_sides() -> None:
    a, b = Value(2.0), Value(-3.0)
    c = a * b + a
    c.backward()
    assert (c.data, a.grad, b.grad) == (-4.0, -2.0, 2.0)


def test_pow_rejects_value_exponent() -> None:
    with pytest.raises(TypeError):
        Value(2.0) ** Value(3.0)


# ---- graph mechanics ----


def test_reused_node_accumulates() -> None:
    a = Value(3.0)
    b = a * a  # db/da = 2a = 6
    b.backward()
    assert_close(a.grad, 6.0)

    a = Value(3.0)
    c = a + a  # dc/da = 2
    c.backward()
    assert_close(a.grad, 2.0)


def test_diamond_graph() -> None:
    # a feeds two branches that merge again; a must be processed after both.
    a = Value(0.3)
    b = a.tanh()
    c = b * 2.0
    d = b.exp()
    e = c * d + b
    e.backward()
    ta = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    tb = ta.tanh()
    te = tb * 2.0 * tb.exp() + tb
    te.backward()
    assert_close(e.data, te.item())
    assert ta.grad is not None
    assert_close(a.grad, ta.grad.item())


def test_backward_twice_is_idempotent() -> None:
    a, b = Value(1.5), Value(-0.5)
    out = (a * b).tanh() + a
    out.backward()
    g1 = (a.grad, b.grad)
    out.backward()
    assert (a.grad, b.grad) == pytest.approx(g1)


def test_topological_order() -> None:
    a, b = Value(1.0), Value(2.0)
    c = a * b
    d = c + a
    e = d * c
    order = impl.topological_order(e)
    assert order[-1] is e
    assert len(order) == len({id(v) for v in order}) == 5
    pos = {id(v): i for i, v in enumerate(order)}
    for v in order:
        for child in v._prev:
            assert pos[id(child)] < pos[id(v)]


def test_deep_chain_no_recursion_error() -> None:
    x = Value(0.0)
    out = x
    for _ in range(3000):
        out = out + 1.0
    out.backward()
    assert out.data == 3000.0
    assert x.grad == 1.0


# ---- compare against PyTorch on composite expressions ----


def test_against_torch_composite() -> None:
    a, b, c = Value(-1.3), Value(0.8), Value(2.2)
    out = ((a * b + c**2).tanh() * (b - a).exp() + (c / b).log() - (a + 3.0).relu() / c) ** 2
    out = 1.0 / (out + 0.5) - 2.0 * a
    out.backward()

    ta, tb, tc = tensors(-1.3, 0.8, 2.2)
    tout = (
        (ta * tb + tc**2).tanh() * (tb - ta).exp() + (tc / tb).log() - (ta + 3.0).relu() / tc
    ) ** 2
    tout = 1.0 / (tout + 0.5) - 2.0 * ta
    tout.backward()

    assert_close(out.data, tout.item())
    for v, t in zip((a, b, c), (ta, tb, tc), strict=True):
        assert t.grad is not None
        assert_close(v.grad, t.grad.item())


def test_finite_difference() -> None:
    def f(x: float, y: float) -> Value:
        vx, vy = Value(x), Value(y)
        return (vx * vy + vx.exp()).tanh() * (vy**2 + 1.0).log() - vx / vy

    x0, y0, h = 0.4, -1.1, 1e-6
    vx, vy = Value(x0), Value(y0)
    out = (vx * vy + vx.exp()).tanh() * (vy**2 + 1.0).log() - vx / vy
    out.backward()
    dx = (f(x0 + h, y0).data - f(x0 - h, y0).data) / (2 * h)
    dy = (f(x0, y0 + h).data - f(x0, y0 - h).data) / (2 * h)
    assert vx.grad == pytest.approx(dx, rel=1e-6)
    assert vy.grad == pytest.approx(dy, rel=1e-6)


# ---- MLP ----


def test_neuron_matches_torch() -> None:
    import random

    n = impl.Neuron(3, random.Random(0), nonlin=True)
    n.b.data = 0.25
    x = [0.5, -1.0, 2.0]
    out = n(x)
    out.backward()

    w = torch.tensor([p.data for p in n.w], dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    tout = torch.tanh(w @ torch.tensor(x, dtype=torch.float64) + b)
    tout.backward()
    assert_close(out.data, tout.item())
    assert w.grad is not None and b.grad is not None
    for p, g in zip(n.w, w.grad.tolist(), strict=True):
        assert_close(p.grad, g)
    assert_close(n.b.grad, b.grad.item())

    lin = impl.Neuron(3, random.Random(0), nonlin=False)
    assert_close(lin(x).data, sum(wi.data * xi for wi, xi in zip(lin.w, x, strict=True)))


def test_mse_loss() -> None:
    p = [Value(1.0), Value(3.0)]
    loss = impl.mse_loss(p, [0.0, 1.0])
    loss.backward()
    assert_close(loss.data, 2.5)
    # d/dp mean((p-y)^2) = 2 (p - y) / n
    assert_close(p[0].grad, 1.0)
    assert_close(p[1].grad, 2.0)


def test_mlp_gradients_match_torch() -> None:
    model = impl.MLP(2, [4, 1], seed=1)
    xs, ys = impl.make_toy_data(n=6, seed=3)
    loss = impl.mse_loss([model(x)[0] for x in xs], ys)
    loss.backward()

    l1, l2 = model.layers
    w1 = torch.tensor([[p.data for p in n.w] for n in l1.neurons], dtype=torch.float64)
    b1 = torch.tensor([n.b.data for n in l1.neurons], dtype=torch.float64)
    w2 = torch.tensor([[p.data for p in n.w] for n in l2.neurons], dtype=torch.float64)
    b2 = torch.tensor([n.b.data for n in l2.neurons], dtype=torch.float64)
    for t in (w1, b1, w2, b2):
        t.requires_grad_(True)
    X = torch.tensor(xs, dtype=torch.float64)
    pred = (torch.tanh(X @ w1.T + b1) @ w2.T + b2).squeeze(-1)
    tloss = ((pred - torch.tensor(ys, dtype=torch.float64)) ** 2).mean()
    tloss.backward()

    assert_close(loss.data, tloss.item())
    assert w1.grad is not None and b1.grad is not None
    assert w2.grad is not None and b2.grad is not None
    grads = torch.cat(
        [
            torch.cat([w1.grad, b1.grad[:, None]], 1).flatten(),
            torch.cat([w2.grad, b2.grad[:, None]], 1).flatten(),
        ]
    )
    ours = [p.grad for p in model.parameters()]
    assert ours == pytest.approx(grads.tolist(), rel=1e-9, abs=1e-12)


def test_training_learns_xor() -> None:
    xs, ys = impl.make_toy_data(n=40, seed=0)
    model = impl.MLP(2, [8, 8, 1], seed=0)
    losses = impl.train_mlp(model, xs, ys, steps=120, lr=0.1)
    assert len(losses) == 120
    assert losses[-1] < 0.25 * losses[0]
    assert impl.accuracy(model, xs, ys) >= 0.95
