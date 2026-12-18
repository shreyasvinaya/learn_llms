from conftest import load_lab

impl = load_lab("l07_moe")

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def identity_router(e: int, k: int, **kw: object) -> "impl.TopKRouter":
    """Router whose logits equal its input (d_model == E), for hand-computed cases."""
    r = impl.TopKRouter(e, e, k, **kw)
    with torch.no_grad():
        r.gate.weight.copy_(torch.eye(e))
    return r


# ---------------------------------------------------------------- expert


def test_swiglu_matches_formula() -> None:
    torch.manual_seed(0)
    m = impl.SwiGLU(6, 10)
    x = torch.randn(3, 4, 6)
    w1, w2, w3 = m.w1.weight, m.w2.weight, m.w3.weight
    a = x @ w1.T
    ref = ((a * torch.sigmoid(a)) * (x @ w3.T)) @ w2.T
    assert torch.allclose(m(x), ref, atol=1e-6)


# ---------------------------------------------------------------- router


def test_router_softmax_topk_and_normalized_weights() -> None:
    torch.manual_seed(0)
    r = impl.TopKRouter(8, 6, 2)
    x = torch.randn(10, 8)
    out = r(x)
    scores = F.softmax(r.gate(x), -1)
    assert out.indices.shape == (10, 2) and out.weights.shape == (10, 2)
    assert torch.equal(out.indices, scores.topk(2, -1).indices)
    top = scores.topk(2, -1).values
    assert torch.allclose(out.weights, top / top.sum(-1, keepdim=True), atol=1e-6)
    assert torch.allclose(out.probs, scores, atol=1e-6)


def test_router_unnormalized_weights_are_raw_scores() -> None:
    r = identity_router(4, 2, normalize=False)
    x = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    out = r(x)
    p = F.softmax(x, -1)
    assert out.indices.tolist() == [[0, 1]]
    assert torch.allclose(out.weights, p[:, :2], atol=1e-6)


def test_router_sigmoid_scores() -> None:
    r = identity_router(4, 2, score_func="sigmoid")
    x = torch.tensor([[2.0, -1.0, 0.5, 0.0]])
    out = r(x)
    s = torch.sigmoid(x)
    assert out.indices.tolist() == [[0, 2]]
    sel = s[:, [0, 2]]
    assert torch.allclose(out.weights, sel / sel.sum(), atol=1e-6)
    assert torch.allclose(out.probs, s / s.sum(), atol=1e-6)


def test_bias_changes_selection_but_not_weights() -> None:
    r = identity_router(4, 1, score_func="sigmoid", normalize=False)
    x = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    r.bias.copy_(torch.tensor([0.0, 0.0, 5.0, 0.0]))
    out = r(x)
    assert out.indices.tolist() == [[2]]
    assert torch.allclose(out.weights, torch.tensor([[0.5]])), "gate uses unbiased sigmoid(0)"
    assert torch.allclose(out.probs, torch.sigmoid(x) / torch.sigmoid(x).sum()), "probs unbiased"
    assert "bias" not in dict(r.named_parameters()), "bias must be a buffer, not a parameter"


# ---------------------------------------------------------------- balancing


def test_expert_counts() -> None:
    idx = torch.tensor([[0, 2], [2, 1], [3, 2]])
    c = impl.expert_counts(idx, 5)
    assert c.tolist() == [1, 1, 3, 1, 0]
    assert c.sum() == idx.numel()


def test_load_balancing_loss_hand_computed_and_gradient() -> None:
    probs = torch.tensor([[0.8, 0.2], [0.6, 0.4]], requires_grad=True)
    loss = impl.load_balancing_loss(probs, torch.tensor([[0], [0]]), 2)
    assert torch.allclose(loss, torch.tensor(1.4))
    loss.backward()
    # d/dP_ij = E * f_j / N, with f = [1, 0]; f itself carries no gradient
    assert probs.grad is not None
    assert torch.allclose(probs.grad, torch.tensor([[1.0, 0.0], [1.0, 0.0]]))


def test_load_balancing_loss_topk_fraction_and_uniform_value() -> None:
    e, n, k = 4, 8, 2
    probs = torch.full((n, e), 1 / e)
    idx = torch.tensor([[i % e, (i + 1) % e] for i in range(n)])
    assert torch.allclose(impl.load_balancing_loss(probs, idx, e), torch.tensor(1.0))
    # all tokens to experts 0 and 1, router confident in them -> loss 2
    probs = torch.tensor([[0.5, 0.5, 0.0, 0.0]]).expand(n, e)
    idx = torch.tensor([[0, 1]]).expand(n, k)
    assert torch.allclose(impl.load_balancing_loss(probs, idx, e), torch.tensor(2.0))


def test_update_bias_sign_rule() -> None:
    b = torch.tensor([0.5, 0.0, -0.2])
    new = impl.update_bias(b, torch.tensor([10, 2, 6]), 0.1)
    assert torch.allclose(new, torch.tensor([0.4, 0.1, -0.2]))
    assert torch.equal(b, torch.tensor([0.5, 0.0, -0.2])), "must not modify the input"
    # magnitude of the imbalance does not matter, only its sign
    assert torch.allclose(
        impl.update_bias(torch.zeros(2), torch.tensor([1000, 0]), 0.01),
        torch.tensor([-0.01, 0.01]),
    )


# ---------------------------------------------------------------- layer


def naive_moe(layer: "impl.MoELayer", x: torch.Tensor) -> torch.Tensor:
    """Token-by-token reference built from the layer's own modules."""
    flat = x.reshape(-1, x.shape[-1])
    r = layer.router(flat)
    rows = []
    for t in range(flat.shape[0]):
        y = sum(
            r.weights[t, j] * layer.experts[int(r.indices[t, j])](flat[t])
            for j in range(r.indices.shape[1])
        )
        if layer.shared is not None:
            y = y + layer.shared(flat[t])
        rows.append(y)
    return torch.stack(rows).reshape(x.shape)


@pytest.mark.parametrize(
    "kw",
    [
        dict(k=2, n_shared=0, score_func="softmax"),
        dict(k=2, n_shared=1, score_func="sigmoid"),
        dict(k=3, n_shared=2, score_func="softmax", normalize=False),
    ],
)
def test_layer_matches_naive_reference(kw: dict[str, int | str | bool]) -> None:
    torch.manual_seed(0)
    layer = impl.MoELayer(d_model=8, d_ff=12, n_experts=6, **kw)
    x = torch.randn(2, 5, 8)
    out = layer(x)
    assert out.y.shape == x.shape
    assert torch.allclose(out.y, naive_moe(layer, x), atol=1e-5)
    assert out.counts.shape == (6,) and out.counts.sum() == 10 * kw["k"]
    r = layer.router(x.reshape(-1, 8))
    ref_aux = impl.load_balancing_loss(r.probs, r.indices, 6)
    assert torch.allclose(out.aux_loss, ref_aux)


def test_k_equals_e_is_dense_softmax_mixture() -> None:
    torch.manual_seed(1)
    layer = impl.MoELayer(d_model=4, d_ff=8, n_experts=3, k=3)
    x = torch.randn(7, 4)
    g = F.softmax(layer.router.gate(x), -1)
    dense = sum(g[:, e : e + 1] * layer.experts[e](x) for e in range(3))
    assert torch.allclose(layer(x).y, dense, atol=1e-5)


def test_layer_gradcheck() -> None:
    torch.manual_seed(2)
    layer = impl.MoELayer(d_model=4, d_ff=6, n_experts=4, k=2, n_shared=1).double()
    x = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: layer(t).y, (x,), eps=1e-6, atol=1e-5)


def test_gradients_reach_router_and_experts() -> None:
    torch.manual_seed(3)
    layer = impl.MoELayer(d_model=8, d_ff=8, n_experts=4, k=1, normalize=False)
    out = layer(torch.randn(32, 8))
    (out.y.square().mean() + 0.01 * out.aux_loss).backward()
    assert layer.router.gate.weight.grad is not None
    assert layer.router.gate.weight.grad.abs().sum() > 0
    for e, expert in enumerate(layer.experts):
        if out.counts[e] > 0:
            assert expert.w1.weight.grad.abs().sum() > 0
        else:
            assert expert.w1.weight.grad is None or expert.w1.weight.grad.abs().sum() == 0


def test_aux_loss_free_bias_balances_skewed_router() -> None:
    torch.manual_seed(4)
    e, d = 8, 16
    layer = impl.MoELayer(d, 4, e, k=2, score_func="sigmoid", bias_update_rate=0.01)
    hot = layer.router.gate.weight[0].detach()
    x = torch.randn(4096, d) + 2.0 * hot / hot.norm()  # tokens lean towards expert 0

    def imbalance() -> float:
        c = impl.expert_counts(layer.router(x).indices, e).float()
        return float(c.max() / c.mean())

    before = imbalance()
    for _ in range(300):
        layer.update_router_bias(impl.expert_counts(layer.router(x).indices, e))
    after = imbalance()
    assert before > 1.5, before
    assert after < 1.15, after
    assert layer.router.bias[0] < 0, "the overloaded expert's bias must go down"
