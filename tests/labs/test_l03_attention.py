from conftest import load_lab

impl = load_lab("l03_attention")

import math  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def test_causal_mask_values() -> None:
    m = impl.causal_mask(4)
    assert m.dtype == torch.bool and m.shape == (4, 4)
    assert torch.equal(
        m, torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]).bool()
    )


def test_sdpa_hand_computed() -> None:
    # One query, two keys: scores = [1, 0] / sqrt(2) -> softmax weights.
    q = torch.tensor([[[1.0, 1.0]]])
    k = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
    v = torch.tensor([[[2.0, 0.0], [0.0, 4.0]]])
    a = 1 / math.sqrt(2)
    w0 = math.exp(a) / (math.exp(a) + 1)
    expected = torch.tensor([[[2 * w0, 4 * (1 - w0)]]])
    torch.testing.assert_close(impl.scaled_dot_product_attention(q, k, v), expected)


@pytest.mark.parametrize("causal", [False, True])
def test_sdpa_matches_torch(causal: bool) -> None:
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 7, 16) for _ in range(3))
    out = impl.scaled_dot_product_attention(q, k, v, causal=causal)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_sdpa_rectangular_and_dv() -> None:
    torch.manual_seed(1)
    q = torch.randn(2, 4, 8)
    k = torch.randn(2, 6, 8)
    v = torch.randn(2, 6, 5)
    out = impl.scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v), atol=1e-5, rtol=1e-5)


def test_sdpa_bool_mask_matches_torch() -> None:
    torch.manual_seed(2)
    q, k, v = (torch.randn(2, 2, 5, 8) for _ in range(3))
    mask = torch.rand(2, 1, 5, 5) > 0.4
    mask[..., 0] = True  # every query sees at least one key
    out = impl.scaled_dot_product_attention(q, k, v, mask=mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_sdpa_gradcheck() -> None:
    torch.manual_seed(3)
    q, k, v = (torch.randn(1, 4, 3, dtype=torch.float64, requires_grad=True) for _ in range(3))
    assert torch.autograd.gradcheck(
        lambda a, b, c: impl.scaled_dot_product_attention(a, b, c, causal=True), (q, k, v)
    )


def test_sdpa_large_scores_stable() -> None:
    q = torch.full((1, 2, 4), 100.0)
    k = torch.full((1, 2, 4), 100.0)
    v = torch.randn(1, 2, 4)
    assert torch.isfinite(impl.scaled_dot_product_attention(q, k, v)).all()


def test_repeat_kv_matches_repeat_interleave() -> None:
    x = torch.randn(2, 3, 5, 4)
    torch.testing.assert_close(impl.repeat_kv(x, 4), x.repeat_interleave(4, dim=1))
    torch.testing.assert_close(impl.repeat_kv(x, 1), x)


def test_rope_cos_sin_values() -> None:
    cos, sin = impl.rope_cos_sin(5, 8, base=10000.0)
    assert cos.shape == (5, 4) and sin.shape == (5, 4)
    theta = torch.tensor([10000.0 ** (-2 * i / 8) for i in range(4)])
    angles = torch.arange(5.0)[:, None] * theta[None]
    torch.testing.assert_close(cos, angles.cos())
    torch.testing.assert_close(sin, angles.sin())


def _rope_complex_reference(x: torch.Tensor, base: float) -> torch.Tensor:
    """RoPE as complex multiplication: z_i = x_i + j x_{i+d/2}, z_i * exp(j m theta_i)."""
    t, d = x.shape[-2], x.shape[-1]
    theta = base ** (-torch.arange(0, d, 2).double() / d)
    rot = torch.polar(torch.ones(t, d // 2, dtype=torch.float64), torch.arange(t)[:, None] * theta)
    z = torch.complex(x[..., : d // 2].double(), x[..., d // 2 :].double()) * rot
    return torch.cat([z.real, z.imag], dim=-1).float()


def test_apply_rope_matches_complex_reference() -> None:
    torch.manual_seed(4)
    x = torch.randn(2, 3, 9, 16)
    cos, sin = impl.rope_cos_sin(9, 16, base=500.0)
    torch.testing.assert_close(
        impl.apply_rope(x, cos, sin), _rope_complex_reference(x, 500.0), atol=1e-5, rtol=1e-5
    )


def test_rope_preserves_norm_and_position_zero() -> None:
    torch.manual_seed(5)
    x = torch.randn(1, 1, 6, 8)
    cos, sin = impl.rope_cos_sin(6, 8)
    y = impl.apply_rope(x, cos, sin)
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
    torch.testing.assert_close(y[..., 0, :], x[..., 0, :])


def test_rope_relative_position_property() -> None:
    # <R_m q, R_n k> must depend only on m - n.
    torch.manual_seed(6)
    q, k = torch.randn(8), torch.randn(8)
    cos, sin = impl.rope_cos_sin(12, 8)

    def score(m: int, n: int) -> float:
        qs = impl.apply_rope(q.expand(12, 8), cos, sin)[m]
        ks = impl.apply_rope(k.expand(12, 8), cos, sin)[n]
        return float(qs @ ks)

    assert score(5, 2) == pytest.approx(score(9, 6), abs=1e-4)
    assert score(3, 3) == pytest.approx(score(10, 10), abs=1e-4)
    assert abs(score(5, 2) - score(5, 4)) > 1e-3


def test_mha_matches_torch_multihead_attention() -> None:
    torch.manual_seed(7)
    d, h, t = 32, 4, 6
    mine = impl.MultiHeadAttention(d, n_heads=h, rope=False)
    ref = torch.nn.MultiheadAttention(d, h, bias=False, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mine.wq.weight, mine.wk.weight, mine.wv.weight]))
        ref.out_proj.weight.copy_(mine.wo.weight)
    x = torch.randn(2, t, d)
    mask = ~torch.ones(t, t, dtype=torch.bool).tril()  # True = blocked for nn.MultiheadAttention
    expected, _ = ref(x, x, x, attn_mask=mask, need_weights=False)
    torch.testing.assert_close(mine(x), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("n_kv", [1, 2, 4])
def test_gqa_with_rope_matches_torch(n_kv: int, causal: bool) -> None:
    torch.manual_seed(8)
    d, h, t, hd = 32, 4, 7, 8
    m = impl.MultiHeadAttention(d, n_heads=h, n_kv_heads=n_kv, rope=True, rope_base=1000.0)
    assert m.wk.weight.shape == (n_kv * hd, d) and m.wv.weight.shape == (n_kv * hd, d)
    x = torch.randn(2, t, d)
    q = m.wq(x).view(2, t, h, hd).transpose(1, 2)
    k = m.wk(x).view(2, t, n_kv, hd).transpose(1, 2)
    v = m.wv(x).view(2, t, n_kv, hd).transpose(1, 2)
    q, k = _rope_complex_reference(q, 1000.0), _rope_complex_reference(k, 1000.0)
    k, v = k.repeat_interleave(h // n_kv, 1), v.repeat_interleave(h // n_kv, 1)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    expected = m.wo(y.transpose(1, 2).reshape(2, t, d))
    torch.testing.assert_close(m(x, causal=causal), expected, atol=1e-5, rtol=1e-5)


def test_gqa_parameter_count() -> None:
    d, h = 64, 8
    full = sum(p.numel() for p in impl.MultiHeadAttention(d, h).parameters())
    gqa = sum(p.numel() for p in impl.MultiHeadAttention(d, h, n_kv_heads=2).parameters())
    assert full == 4 * d * d
    assert gqa == 2 * d * d + 2 * d * (2 * d // h)


def test_attention_is_causal() -> None:
    torch.manual_seed(9)
    m = impl.MultiHeadAttention(16, n_heads=2, n_kv_heads=1)
    x = torch.randn(1, 6, 16)
    x2 = x.clone()
    x2[:, 4:] = torch.randn(1, 2, 16)
    torch.testing.assert_close(m(x)[:, :4], m(x2)[:, :4])
    assert not torch.allclose(m(x)[:, 4:], m(x2)[:, 4:])
