from conftest import load_lab

impl = load_lab("l05_kv_cache_sampling")

import functools  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

NEG_INF = float("-inf")


def make_model(seed: int = 0, **kw: int) -> "impl.TinyDecoder":
    torch.manual_seed(seed)
    model = impl.TinyDecoder(impl.Config(**kw)).eval()
    return model


def reference_forward(model: "impl.TinyDecoder", idx: torch.Tensor) -> torch.Tensor:
    """Independent full-sequence forward using torch's fused causal attention."""
    t = idx.shape[1]
    x = model.tok_emb(idx) + model.pos_emb(torch.arange(t))
    for block in model.blocks:
        a = block.attn
        h = block.norm1(x)
        b, _, d = h.shape
        q, k, v = a.qkv(h).split(d, dim=-1)
        q, k, v = (z.view(b, t, a.n_heads, a.head_dim).transpose(1, 2) for z in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + a.proj(o.transpose(1, 2).reshape(b, t, d))
        x = x + block.mlp(block.norm2(x))
    return model.head(model.norm(x))


# ---------------------------------------------------------------- mask and cache


def test_causal_mask_square_is_lower_triangular() -> None:
    m = impl.causal_mask(4, 4)
    assert m.dtype == torch.bool and m.shape == (4, 4)
    assert torch.equal(m, torch.ones(4, 4, dtype=torch.bool).tril())


def test_causal_mask_with_offset() -> None:
    m = impl.causal_mask(2, 5)
    expected = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    assert torch.equal(m, expected)
    # a single decode query sees every key
    assert impl.causal_mask(1, 7).all()


def test_kv_cache_update_writes_at_pos_and_returns_prefix() -> None:
    cache = impl.KVCache(n_layers=2, batch_size=1, n_heads=2, max_seq_len=8, head_dim=3)
    k1, v1 = torch.randn(1, 2, 3, 3), torch.randn(1, 2, 3, 3)
    k, v = cache.update(1, k1, v1)
    assert k.shape == (1, 2, 3, 3) and torch.equal(k, k1) and torch.equal(v, v1)
    assert cache.pos == 0, "update must not move pos; the model calls advance()"
    cache.advance(3)
    k2, v2 = torch.randn(1, 2, 1, 3), torch.randn(1, 2, 1, 3)
    k, v = cache.update(1, k2, v2)
    assert k.shape == (1, 2, 4, 3)
    assert torch.equal(k[:, :, :3], k1) and torch.equal(k[:, :, 3:], k2)
    assert torch.equal(v[:, :, 3:], v2)
    assert torch.count_nonzero(cache.k[0]) == 0, "layer 0 must be untouched"


def test_kv_cache_overflow_raises() -> None:
    cache = impl.KVCache(1, 1, 1, max_seq_len=4, head_dim=2)
    cache.advance(3)
    with pytest.raises(ValueError):
        cache.update(0, torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2))


# ---------------------------------------------------------------- model


@torch.no_grad()
def test_uncached_forward_matches_reference() -> None:
    model = make_model()
    idx = torch.randint(0, 64, (2, 11))
    assert torch.allclose(model(idx), reference_forward(model, idx), atol=1e-5)


@torch.no_grad()
def test_cached_token_by_token_matches_uncached() -> None:
    model = make_model(1)
    idx = torch.randint(0, 64, (3, 13))
    full = model(idx)
    cache = model.new_cache(3)
    steps = [model(idx[:, i : i + 1], cache) for i in range(idx.shape[1])]
    assert cache.pos == 13
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-5)


@torch.no_grad()
def test_prefill_then_chunks_matches_uncached() -> None:
    model = make_model(2)
    idx = torch.randint(0, 64, (2, 20))
    full = model(idx)
    cache = model.new_cache(2)
    parts = [model(idx[:, a:b], cache) for a, b in [(0, 7), (7, 8), (8, 12), (12, 20)]]
    assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-5)


@torch.no_grad()
def test_cached_forward_uses_absolute_positions() -> None:
    """The 2nd token's logits must depend on its position: compare with position-0 logits."""
    model = make_model(3)
    tok = torch.tensor([[5]])
    cache = model.new_cache(1)
    model(torch.tensor([[7]]), cache)
    second = model(tok, cache)
    assert torch.allclose(second, model(torch.tensor([[7, 5]]))[:, 1:], atol=1e-5)
    assert not torch.allclose(second, model(tok), atol=1e-3)


def test_generate_greedy_cached_equals_uncached() -> None:
    model = make_model(4)
    prompt = torch.randint(0, 64, (2, 5))
    a = impl.generate(model, prompt, 20, use_cache=True)
    b = impl.generate(model, prompt, 20, use_cache=False)
    assert a.shape == (2, 25)
    assert torch.equal(a[:, :5], prompt)
    assert torch.equal(a, b)


@torch.no_grad()
def test_generate_greedy_matches_manual_argmax_loop() -> None:
    model = make_model(5)
    idx = torch.randint(0, 64, (1, 4))
    out = impl.generate(model, idx, 6)
    for _ in range(6):
        nxt = reference_forward(model, idx)[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
    assert torch.equal(out, idx)


def test_generate_sampled_cached_equals_uncached_with_same_seed() -> None:
    model = make_model(6)
    prompt = torch.randint(0, 64, (2, 3))
    outs = []
    for use_cache in (True, False):
        g = torch.Generator().manual_seed(123)
        sampler = functools.partial(impl.sample, temperature=1.0, top_k=10, generator=g)
        outs.append(impl.generate(model, prompt, 15, sampler=sampler, use_cache=use_cache))
    assert torch.equal(outs[0], outs[1])


# ---------------------------------------------------------------- sampling rules

PROBS = torch.tensor([0.05, 0.5, 0.15, 0.3])  # sorted order: 1, 3, 2, 0
LOGITS = PROBS.log()


def kept(filtered: torch.Tensor) -> list[int]:
    return torch.nonzero(filtered > NEG_INF).flatten().tolist()


def test_greedy() -> None:
    logits = torch.tensor([[0.1, 3.0, -1.0], [5.0, 0.0, 4.9]])
    assert impl.greedy(logits).tolist() == [1, 0]


def test_temperature() -> None:
    logits = torch.randn(3, 10)
    for t in (0.5, 1.0, 2.0):
        got = impl.apply_temperature(logits, t).softmax(-1)
        assert torch.allclose(got, F.softmax(logits / t, -1), atol=1e-6)
    # low temperature sharpens, high flattens
    p_low = impl.apply_temperature(LOGITS, 0.5).softmax(-1)
    p_high = impl.apply_temperature(LOGITS, 2.0).softmax(-1)
    assert p_low.max() > PROBS.max() > p_high.max()
    with pytest.raises(ValueError):
        impl.apply_temperature(logits, 0.0)


def test_top_k_matches_torch_topk() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 50)
    out = impl.top_k_filter(logits, 7)
    keep = out > NEG_INF
    assert keep.sum(-1).tolist() == [7] * 4
    top = logits.topk(7, -1).indices
    assert keep.gather(-1, top).all()
    assert torch.equal(out[keep], logits[keep]), "kept logits must be unchanged"


def test_top_p_hand_computed() -> None:
    assert kept(impl.top_p_filter(LOGITS, 0.4)) == [1]
    assert kept(impl.top_p_filter(LOGITS, 0.6)) == [1, 3]
    assert kept(impl.top_p_filter(LOGITS, 0.9)) == [1, 2, 3]
    assert kept(impl.top_p_filter(LOGITS, 0.99)) == [0, 1, 2, 3]
    assert kept(impl.top_p_filter(LOGITS, 1e-6)) == [1], "top token is always kept"


def test_top_p_rowwise_and_values_unchanged() -> None:
    torch.manual_seed(1)
    logits = torch.randn(6, 30) * 2
    p = 0.7
    out = impl.top_p_filter(logits, p)
    for row, frow in zip(logits, out, strict=True):
        probs, order = row.softmax(-1).sort(descending=True)
        n = int((probs.cumsum(0) < p).sum()) + 1  # smallest prefix with mass >= p
        assert set(kept(frow)) == set(order[:n].tolist())
    keep = out > NEG_INF
    assert torch.equal(out[keep], logits[keep])


def test_top_p_boundary_mass_exactly_p() -> None:
    # four equal logits: probs are exactly 0.25, so the top 2 reach mass 0.5 = p exactly
    out = impl.top_p_filter(torch.zeros(3, 4), 0.5)
    assert (out > NEG_INF).sum(-1).tolist() == [2, 2, 2], "smallest set with mass >= p"


def test_min_p_boundary_keeps_tokens_at_threshold() -> None:
    # equal logits: every prob equals p * max_prob when p = 1, so all are kept (strict <)
    assert kept(impl.min_p_filter(torch.zeros(4), 1.0)) == [0, 1, 2, 3]


def test_min_p_hand_computed() -> None:
    assert kept(impl.min_p_filter(LOGITS, 0.25)) == [1, 2, 3]  # threshold 0.125
    assert kept(impl.min_p_filter(LOGITS, 0.7)) == [1]  # threshold 0.35
    assert kept(impl.min_p_filter(LOGITS, 0.0)) == [0, 1, 2, 3]
    # threshold is relative to each row's max probability
    two = torch.stack([LOGITS, torch.tensor([0.4, 0.3, 0.2, 0.1]).log()])
    out = impl.min_p_filter(two, 0.55)
    assert kept(out[0]) == [1, 3] and kept(out[1]) == [0, 1]


def test_sample_temperature_zero_is_greedy() -> None:
    logits = torch.randn(5, 20)
    assert torch.equal(impl.sample(logits, temperature=0.0), logits.argmax(-1))


def test_sample_shape_and_support() -> None:
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 3, 40)
    ids = impl.sample(logits, top_k=3, generator=g)
    assert ids.shape == (2, 3)
    top = logits.topk(3, -1).indices
    assert (top == ids[..., None]).any(-1).all()


def test_sample_empirical_distribution() -> None:
    g = torch.Generator().manual_seed(0)
    n = 40_000
    logits = LOGITS.expand(n, 4)
    # temperature 2 then top-p 0.75: probs ∝ sqrt(PROBS) = [.12, .38, .21, .29]; keep 1, 3, 2.
    # Top-p before temperature would keep only 1, 3 (mass above token 2 is 0.8 >= 0.75).
    ids = impl.sample(logits, temperature=2.0, top_p=0.75, generator=g)
    freq = torch.bincount(ids, minlength=4).float() / n
    target = PROBS.sqrt()
    target[0] = 0
    target /= target.sum()
    assert torch.allclose(freq, target, atol=0.01), (freq, target)


def test_sample_min_p_empirical_distribution() -> None:
    g = torch.Generator().manual_seed(1)
    n = 40_000
    ids = impl.sample(LOGITS.expand(n, 4), min_p=0.5, generator=g)
    freq = torch.bincount(ids, minlength=4).float() / n
    assert torch.allclose(freq, torch.tensor([0, 0.625, 0, 0.375]), atol=0.01), freq
