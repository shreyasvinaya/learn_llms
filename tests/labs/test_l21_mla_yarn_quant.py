from conftest import load_lab

impl = load_lab("l21_mla_yarn_quant")

import copy  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def close(a: torch.Tensor, b: torch.Tensor) -> None:
    """Tight float64 comparison."""
    torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


GiB = 2**30


# =====================================================================================
# Part 1 · MLA
# =====================================================================================


def ref_rope(x: torch.Tensor, pos: torch.Tensor, base: float) -> torch.Tensor:
    """Independent RoPE: interleaved pairs as complex numbers times exp(i * pos * theta)."""
    d = x.shape[-1]
    theta = base ** (-2.0 * torch.arange(d // 2, dtype=torch.float64) / d)
    rot = torch.polar(torch.ones(len(pos), d // 2, dtype=torch.float64), pos[:, None] * theta)
    xc = torch.view_as_complex(x.reshape(*x.shape[:-1], d // 2, 2).contiguous())
    return torch.view_as_real(xc * rot).flatten(-2)


def ref_mla_full(p: impl.MLAParams, cfg: impl.MLAConfig, h: torch.Tensor) -> torch.Tensor:
    """Causal MLA over a whole sequence, written as plain MHA and run with torch SDPA."""
    t, nh, dh, dr = h.shape[0], cfg.n_heads, cfg.d_head, cfg.d_rope
    pos = torch.arange(t, dtype=torch.float64)
    c = h @ p.w_dkv.T
    k_c = torch.stack([c @ p.w_uk[i].T for i in range(nh)])  # (H, T, dh)
    v = torch.stack([c @ p.w_uv[i].T for i in range(nh)])
    k_r = ref_rope(h @ p.w_kr.T, pos, cfg.rope_base).expand(nh, t, dr)
    q_c = (h @ p.w_q.T).view(t, nh, dh).transpose(0, 1)
    q_r = ref_rope((h @ p.w_qr.T).view(t, nh, dr).transpose(0, 1), pos, cfg.rope_base)
    q = torch.cat([q_c, q_r], -1)
    k = torch.cat([k_c, k_r], -1)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1 / math.sqrt(dh + dr))
    return o.transpose(0, 1).reshape(t, nh * dh) @ p.w_o.T


@pytest.fixture(scope="module")
def mla() -> tuple:
    cfg = impl.MLAConfig()
    p = impl.init_mla_params(cfg, seed=0)
    h = torch.randn(
        14, cfg.d_model, generator=torch.Generator().manual_seed(1), dtype=torch.float64
    )
    return cfg, p, h


def test_mla_compress_caches_latent_and_shared_rope_key(mla: tuple) -> None:
    cfg, p, h = mla
    pos = torch.arange(5)
    c, kr = impl.mla_compress(p, cfg, h[:5], pos)
    assert c.shape == (5, cfg.d_c) and kr.shape == (5, cfg.d_rope)
    close(c, h[:5] @ p.w_dkv.T)
    close(kr, ref_rope(h[:5] @ p.w_kr.T, pos.double(), cfg.rope_base))
    # The latent carries no position (so W_UK can be absorbed); the RoPE key does.
    c2, kr2 = impl.mla_compress(p, cfg, h[:5], pos + 100)
    close(c2, c)
    assert not torch.allclose(kr2, kr)


def test_mla_naive_matches_sdpa_reference(mla: tuple) -> None:
    cfg, p, h = mla
    pos = torch.arange(h.shape[0])
    c, kr = impl.mla_compress(p, cfg, h, pos)
    got = impl.mla_attention_naive(p, cfg, h, pos, c, kr)
    close(got, ref_mla_full(p, cfg, h))


def test_absorbed_weights_shapes(mla: tuple) -> None:
    cfg, p, _ = mla
    a = impl.absorb_weights(p, cfg)
    assert a.w_q_lat.shape == (cfg.n_heads, cfg.d_c, cfg.d_model)
    assert a.w_o_lat.shape == (cfg.d_model, cfg.n_heads, cfg.d_c)


def test_absorbed_matches_naive_prefill_and_decode(mla: tuple) -> None:
    cfg, p, h = mla
    a = impl.absorb_weights(p, cfg)
    full = ref_mla_full(p, cfg, h)
    n_prefill = 8
    pos = torch.arange(n_prefill)
    c, kr = impl.mla_compress(p, cfg, h[:n_prefill], pos)
    naive = impl.mla_attention_naive(p, cfg, h[:n_prefill], pos, c, kr)
    absorbed = impl.mla_attention_absorbed(a, cfg, h[:n_prefill], pos, c, kr)
    close(absorbed, naive)
    close(absorbed, full[:n_prefill])
    for t in range(n_prefill, h.shape[0]):  # 6 decode steps, one token each
        pos_t = torch.tensor([t])
        c_t, kr_t = impl.mla_compress(p, cfg, h[t : t + 1], pos_t)
        c, kr = torch.cat([c, c_t]), torch.cat([kr, kr_t])
        naive = impl.mla_attention_naive(p, cfg, h[t : t + 1], pos_t, c, kr)
        absorbed = impl.mla_attention_absorbed(a, cfg, h[t : t + 1], pos_t, c, kr)
        close(absorbed, naive)
        close(absorbed, full[t : t + 1])
    # The cache holds d_c + d_rope numbers per token: the MLA formula with L = 1, fp64.
    per_token = (c.numel() + kr.numel()) * 8 // h.shape[0]
    assert per_token == impl.kv_cache_bytes_per_token(
        "mla", 1, d_c=cfg.d_c, d_rope=cfg.d_rope, bytes_per_el=8
    )


def test_absorbed_is_causal(mla: tuple) -> None:
    """Changing future tokens must not change earlier outputs (a missing mask fails)."""
    cfg, p, h = mla
    a = impl.absorb_weights(p, cfg)
    pos = torch.arange(h.shape[0])
    h2 = h.clone()
    h2[9:] += 1.0
    out1 = impl.mla_attention_absorbed(a, cfg, h, pos, *impl.mla_compress(p, cfg, h, pos))
    out2 = impl.mla_attention_absorbed(a, cfg, h2, pos, *impl.mla_compress(p, cfg, h2, pos))
    close(out1[:9], out2[:9])
    assert not torch.allclose(out1[9:], out2[9:])


def test_kv_cache_bytes_match_lessons() -> None:
    kv = impl.kv_cache_bytes_per_token
    # Qwen3-32B: 64 layers, 64 query heads, 8 KV heads, d_head 128, BF16 (M09, M18).
    assert kv("gqa", 64, n_heads=64, n_kv_heads=8, d_head=128) == 262_144
    assert kv("mha", 64, n_heads=64, d_head=128) == 2 * 2**20
    assert kv("mqa", 64, n_heads=64, d_head=128) == 32 * 2**10
    assert kv("gqa", 64, n_kv_heads=8, d_head=128) * 32_768 / GiB == pytest.approx(8.0)
    # DeepSeek-V3: 61 layers, d_c = 512, d_rope = 64, BF16.
    v3 = kv("mla", 61, n_heads=128, d_c=512, d_rope=64)
    assert v3 == 70_272
    assert v3 * 32_768 / GiB == pytest.approx(2.14, abs=0.01)
    assert kv("mla", 61, d_c=512, d_rope=64, bytes_per_el=1) == 35_136  # FP8 cache halves it
    # "Equal to GQA with only 2.25 groups": 576 / (2 * 128).
    assert kv("mla", 1, d_c=512, d_rope=64) / kv("gqa", 1, n_kv_heads=1, d_head=128) == 2.25


def test_kv_cache_bytes_structure() -> None:
    kv = impl.kv_cache_bytes_per_token
    # MLA caches one latent per token, shared by all heads: no dependence on n_heads.
    assert kv("mla", 10, n_heads=8, d_c=96, d_rope=16) == kv(
        "mla", 10, n_heads=64, d_c=96, d_rope=16
    )
    # GQA spans MHA (n_kv = n_h) and MQA (n_kv = 1).
    assert kv("gqa", 7, n_heads=16, n_kv_heads=16, d_head=64) == kv("mha", 7, n_heads=16, d_head=64)
    assert kv("gqa", 7, n_heads=16, n_kv_heads=1, d_head=64) == kv("mqa", 7, n_heads=16, d_head=64)
    with pytest.raises(ValueError):
        kv("linear", 1)


# =====================================================================================
# Part 2 · YaRN
# =====================================================================================


def ref_yarn_np(d: int, b: float, s: float, L: int, alpha: float, beta: float) -> np.ndarray:
    """YaRN paper Eqs. 8-13, written over the pair index d_i in numpy."""
    out = []
    for i in range(d // 2):
        theta = b ** (-2 * i / d)
        lam = 2 * math.pi * b ** (2 * i / d)
        r = L / lam
        if r < alpha:
            gamma = 0.0
        elif r > beta:
            gamma = 1.0
        else:
            gamma = (r - alpha) / (beta - alpha)
        out.append((1 - gamma) * theta / s + gamma * theta)
    return np.array(out)


YARN_CASES = [
    (128, 1e6, 4.0, 32_768, 1.0, 32.0),  # Qwen3-like, the M08 worked example
    (64, 1e4, 40.0, 4_096, 1.0, 32.0),  # DeepSeek-V3 scale factor on a small head
    (32, 5e5, 8.0, 8_192, 2.0, 16.0),  # non-default ramp edges
]


@pytest.mark.parametrize(("d", "b", "s", "L", "alpha", "beta"), YARN_CASES)
def test_yarn_matches_paper_reference(
    d: int, b: float, s: float, L: int, alpha: float, beta: float
) -> None:
    got = impl.yarn_inv_freq(d, b, s, L, alpha, beta)
    np.testing.assert_allclose(got.numpy(), ref_yarn_np(d, b, s, L, alpha, beta), rtol=1e-12)


def test_yarn_bands_for_qwen3_example() -> None:
    d, b, s, L = 128, 1e6, 4.0, 32_768
    inv = impl.rope_inv_freq(d, b)
    new = impl.yarn_inv_freq(d, b, s, L)
    ratio = (new / inv).numpy()
    turns = (L * inv / (2 * math.pi)).numpy()
    fast, slow = turns > 32, turns < 1
    np.testing.assert_allclose(ratio[fast], 1.0, rtol=1e-12)  # high frequencies unchanged
    np.testing.assert_allclose(ratio[slow], 1 / s, rtol=1e-12)  # low frequencies divided by s
    # M08: 24 pairs untouched, 24 divided by 4, 16 blended.
    assert (np.isclose(ratio, 1.0).sum(), np.isclose(ratio, 1 / s).sum()) == (24, 24)
    # The ramp is monotone: from fast to slow pairs the factor only goes down.
    assert np.all(np.diff(ratio) <= 1e-15)


def test_yarn_ramp_values() -> None:
    r = torch.tensor([0.0, 0.5, 1.0, 16.5, 32.0, 33.0, 1e4], dtype=torch.float64)
    got = impl.yarn_ramp(r, 1.0, 32.0)
    torch.testing.assert_close(got, torch.tensor([0, 0, 0, 0.5, 1, 1, 1], dtype=torch.float64))
    r = torch.linspace(0, 50, 501, dtype=torch.float64)
    assert torch.all(torch.diff(impl.yarn_ramp(r, 1.0, 32.0)) >= 0)


def test_pi_and_ntk_aware() -> None:
    d, b, s = 128, 1e6, 4.0
    inv = impl.rope_inv_freq(d, b)
    close(impl.pi_inv_freq(d, b, s), inv / s)
    ntk = impl.ntk_aware_inv_freq(d, b, s)
    assert ntk[0].item() == pytest.approx(inv[0].item(), rel=1e-12)  # fastest pair kept
    assert (ntk[-1] / inv[-1]).item() == pytest.approx(1 / s, rel=1e-12)  # slowest / s
    # The new base is b * s^(d/(d-2)) ~ 4.09e6 (M08): theta_1 = b'^(-2/d).
    b_new = ntk[1].item() ** (-d / 2)
    assert b_new == pytest.approx(4.09e6, rel=0.01)
    # NTK-aware lies between "keep" and PI for every pair.
    assert torch.all(ntk <= inv + 1e-15) and torch.all(ntk >= inv / s - 1e-15)


@pytest.mark.parametrize(
    ("s", "expected"), [(1.0, 1.0), (4.0, 1.1386), (8.0, 1.2079), (40.0, 1.3689)]
)
def test_yarn_attention_factor(s: float, expected: float) -> None:
    assert impl.yarn_attention_factor(s) == pytest.approx(expected, abs=1e-4)


def test_scale_one_is_plain_rope() -> None:
    d, b, L = 64, 1e4, 4_096
    inv = impl.rope_inv_freq(d, b)
    for f in (impl.pi_inv_freq(d, b, 1.0), impl.ntk_aware_inv_freq(d, b, 1.0)):
        close(f, inv)
    close(impl.yarn_inv_freq(d, b, 1.0, L), inv)
    pos = torch.arange(0, 9000, 37)
    cos, sin = impl.yarn_rope_tables(d, b, 1.0, L, pos)
    ang = pos.double()[:, None] * inv[None, :]
    close(cos, ang.cos())
    close(sin, ang.sin())


def test_yarn_tables_scale_logits_by_one_over_t() -> None:
    d, b, s, L = 64, 1e4, 16.0, 4_096
    g = torch.Generator().manual_seed(3)
    q = torch.randn(1, d, generator=g, dtype=torch.float64)
    k = torch.randn(1, d, generator=g, dtype=torch.float64)
    pq, pk = torch.tensor([60_000]), torch.tensor([123])
    cq, sq = impl.yarn_rope_tables(d, b, s, L, pq)
    ck, sk = impl.yarn_rope_tables(d, b, s, L, pk)
    logit = impl.apply_rope_tables(q, cq, sq) @ impl.apply_rope_tables(k, ck, sk).T
    inv = impl.yarn_inv_freq(d, b, s, L)
    plain = ref_rope_inv(q, pq, inv) @ ref_rope_inv(k, pk, inv).T
    m = 0.1 * math.log(s) + 1
    close(logit, plain * m * m)


def ref_rope_inv(x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    rot = torch.polar(
        torch.ones(len(pos), d // 2, dtype=torch.float64), pos.double()[:, None] * inv
    )
    xc = torch.view_as_complex(x.reshape(*x.shape[:-1], d // 2, 2).contiguous())
    return torch.view_as_real(xc * rot).flatten(-2)


# =====================================================================================
# Part 3 · Quantization
# =====================================================================================


def ref_fake_quant_sym(w: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """Independent symmetric absmax fake quantization, loop over rows and groups."""
    qmax = 2 ** (bits - 1) - 1
    out = torch.empty_like(w)
    for r in range(w.shape[0]):
        for j in range(0, w.shape[1], group):
            blk = w[r, j : j + group]
            sc = blk.abs().max() / qmax
            out[r, j : j + group] = torch.round(blk / sc) * sc
    return out


def rand_w(shape: tuple[int, int], seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(*shape, generator=g) * 0.02
    w[torch.rand(*shape, generator=g) < 0.01] *= 20  # a few outliers, as in real weights
    return w


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("group", [32, 64, 128])
def test_symmetric_roundtrip_bound_and_reference(bits: int, group: int) -> None:
    w = rand_w((16, 256), seed=bits * 1000 + group)
    q, scale = impl.quantize_symmetric(w, bits, group)
    qmax = 2 ** (bits - 1) - 1
    assert q.dtype == torch.int8 and q.shape == (16 * 256 // group, group)
    assert scale.shape == (16 * 256 // group, 1)
    assert int(q.abs().max()) <= qmax
    deq = impl.dequantize_symmetric(q, scale, w.shape)
    assert deq.shape == w.shape
    err = (w - deq).abs().reshape(-1, group)
    assert torch.all(err <= scale / 2 + 1e-7)  # round-to-nearest error bound, per element
    torch.testing.assert_close(deq, ref_fake_quant_sym(w, bits, group), rtol=0, atol=1e-7)


def test_all_zero_group_stays_zero() -> None:
    """A group of zeros (e.g. a pruned block) must come back as zeros, not NaN (0 / 0)."""
    w = rand_w((4, 128), seed=13)
    w[1, 32:64] = 0.0
    for bits in (8, 4):
        sym = impl.dequantize_symmetric(*impl.quantize_symmetric(w, bits, 32), w.shape)
        asym = impl.dequantize_asymmetric(*impl.quantize_asymmetric(w, bits, 32), w.shape)
        for deq in (sym, asym):
            assert torch.isfinite(deq).all()
            assert torch.equal(deq[1, 32:64], torch.zeros(32))


def test_groups_run_along_rows() -> None:
    """An outlier changes only its own group (grouping over the wrong axis fails)."""
    w = rand_w((8, 256), seed=7)
    w_out = w.clone()
    w_out[2, 70] = 5.0  # row 2, group 1 for group size 64
    d0 = impl.dequantize_symmetric(*impl.quantize_symmetric(w, 4, 64), w.shape)
    d1 = impl.dequantize_symmetric(*impl.quantize_symmetric(w_out, 4, 64), w.shape)
    changed = (d0 != d1).any(dim=1).nonzero().flatten().tolist()
    assert changed == [2]
    assert torch.equal(d0[2, :64], d1[2, :64]) and torch.equal(d0[2, 128:], d1[2, 128:])


@pytest.mark.parametrize("bits", [8, 4])
def test_asymmetric_roundtrip(bits: int) -> None:
    g = torch.Generator().manual_seed(11)
    w = torch.cat([torch.rand(8, 128, generator=g), torch.randn(8, 128, generator=g) - 0.5], 0)
    w[3, 5] = 0.0  # all-positive row: 0 becomes the group minimum
    w[12, 70] = 0.0  # mixed-sign row: 0 sits inside the range
    q, scale, zero = impl.quantize_asymmetric(w, bits, 64)
    assert q.dtype == torch.uint8 and int(q.max()) <= 2**bits - 1
    assert zero.shape == scale.shape and not zero.is_floating_point()
    assert int(zero.min()) >= 0 and int(zero.max()) <= 2**bits - 1  # zero point is a valid code
    deq = impl.dequantize_asymmetric(q, scale, zero, w.shape)
    assert torch.all((w - deq).abs().reshape(-1, 64) <= scale / 2 + 1e-6)
    assert deq[3, 5].item() == 0.0 and deq[12, 70].item() == 0.0  # 0 is exactly representable
    # On all-positive weights the zero point uses the whole grid: lower error than symmetric.
    pos_w = w[:8]
    mse_a = (
        (
            impl.dequantize_asymmetric(*impl.quantize_asymmetric(pos_w, bits, 64), pos_w.shape)
            - pos_w
        )
        .pow(2)
        .mean()
    )
    mse_s = (
        (impl.dequantize_symmetric(*impl.quantize_symmetric(pos_w, bits, 64), pos_w.shape) - pos_w)
        .pow(2)
        .mean()
    )
    assert mse_a < 0.5 * mse_s


def test_pack_int4_layout_and_roundtrip() -> None:
    q = torch.tensor([1, -1, 7, -8, 0, 3], dtype=torch.int8)
    packed = impl.pack_int4(q)
    assert packed.dtype == torch.uint8 and packed.shape == (3,)
    # Brute-force layout: low nibble = element 2j, high nibble = element 2j+1, two's complement.
    expected = [(int(q[2 * j]) & 0xF) | ((int(q[2 * j + 1]) & 0xF) << 4) for j in range(3)]
    assert packed.tolist() == expected == [0xF1, 0x87, 0x30]
    g = torch.Generator().manual_seed(5)
    q2 = torch.randint(-8, 8, (6, 64), generator=g, dtype=torch.int8)
    p2 = impl.pack_int4(q2)
    assert p2.shape == (6, 32)
    u = impl.unpack_int4(p2)
    assert u.dtype == torch.int8 and torch.equal(u, q2)
    # Real use: INT4 codes from quantize_symmetric survive packing.
    codes, _ = impl.quantize_symmetric(rand_w((4, 128), seed=9), 4, 32)
    assert torch.equal(impl.unpack_int4(impl.pack_int4(codes)), codes)


# ---------------------------------------------------------------- model level

BUDGET = 0.0125  # nats; the open-ended part must stay within it


@pytest.fixture(scope="module")
def trained() -> tuple:
    model, (x, y) = impl.train_tiny_lm(seed=0)
    return model, x, y, impl.eval_loss(model, x, y)


def loss_delta(trained: tuple, bits: int, group: int, keep: list[str] | None = None) -> float:
    model, x, y, base = trained
    q_model = impl.quantize_model(model, bits, group, keep or [])
    return impl.eval_loss(q_model, x, y) - base


def test_quantize_model_matches_reference(trained: tuple) -> None:
    model = trained[0]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    q_model = impl.quantize_model(model, 4, 64, keep=["fc2"])
    for k, v in model.state_dict().items():  # the input model is untouched
        assert torch.equal(v, before[k])
    for name in ["fc1", "fc3", "head"]:
        w = model.get_submodule(name).weight
        torch.testing.assert_close(
            q_model.get_submodule(name).weight, ref_fake_quant_sym(w, 4, 64), rtol=0, atol=1e-7
        )
        assert torch.equal(q_model.get_submodule(name).bias, model.get_submodule(name).bias)
    assert torch.equal(q_model.fc2.weight, model.fc2.weight)
    assert torch.equal(q_model.embed.weight, model.embed.weight)


def test_int8_hurts_less_than_int4(trained: tuple) -> None:
    for group in (32, 128):
        d8, d4 = loss_delta(trained, 8, group), loss_delta(trained, 4, group)
        assert abs(d8) < 1e-3 < d4
        assert abs(d8) < 0.1 * d4


def test_smaller_groups_give_smaller_error(trained: tuple) -> None:
    model = trained[0]
    mse = []
    for group in (32, 64, 128):
        q_model = impl.quantize_model(model, 4, group)
        mse.append(
            sum(
                (q_model.get_submodule(n).weight - model.get_submodule(n).weight)
                .pow(2)
                .sum()
                .item()
                for n in impl.linear_layer_names(model)
            )
        )
    assert mse[0] < mse[1] < mse[2]
    assert loss_delta(trained, 4, 32) < loss_delta(trained, 4, 128)


def test_open_ended_mixed_precision_meets_budget(trained: tuple) -> None:
    model, x, y, _ = trained
    names = impl.linear_layer_names(model)
    assert loss_delta(trained, 4, 128) > BUDGET  # quantizing everything is over budget
    keep = impl.choose_high_precision_layers(model, x, y, 4, 128, BUDGET)
    assert set(keep) <= set(names)
    sizes = {n: model.get_submodule(n).weight.numel() for n in names}
    kept_frac = sum(sizes[n] for n in set(keep)) / sum(sizes.values())
    assert kept_frac <= 0.5, f"kept {kept_frac:.0%} of linear weights in full precision"
    # Grade with the test's own quantizer, not the learner's.
    ref_model = copy.deepcopy(model)
    with torch.no_grad():
        for n in names:
            if n not in keep:
                w = ref_model.get_submodule(n).weight
                w.copy_(ref_fake_quant_sym(w, 4, 128))
    delta = impl.eval_loss(ref_model, x, y) - impl.eval_loss(model, x, y)
    assert delta <= BUDGET, f"loss delta {delta:.4f} > budget {BUDGET}"
