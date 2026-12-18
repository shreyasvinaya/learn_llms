# L05 · KV Cache and Sampling

## Goal

Add a KV cache to a tiny decoder-only transformer and prove that cached and uncached
logits are the same. Then write the five sampling rules every inference engine has:
greedy, temperature, top-k, top-p (nucleus) and min-p.

## Read first

- **M18** · Inference: KV Cache, Batching and Quantization (main lesson)
- **M06** and **M07** if causal attention and the decoder block are not fresh.

## Files

- `exercise.py` — your file. Every function that raises `NotImplementedError("TODO: ...")` is yours to write. Hints are in each docstring under "Notes".
- `solution.py` — the reference. Look only when you are stuck.
- Tests: `tests/labs/test_l05_kv_cache_sampling.py`.

## Steps

1. **`causal_mask(q_len, kv_len)`**. When you decode with a cache, the queries are only the *new* tokens but the keys are *all* tokens. Query `i` is at position `kv_len - q_len + i`. Get the offset right: it is the most common KV-cache bug.
2. **`KVCache.update`**. The cache is pre-allocated with shape `(layers, batch, heads, max_seq_len, head_dim)`. Write the new keys and values at `pos : pos + t` and return the slices `0 : pos + t`. Do not move `pos`: the model does that once per forward pass with `advance`.
3. **`CausalSelfAttention.forward`**. Standard multi-head attention, except that `k` and `v` go through the cache when one is given. Queries have length `t`; keys have length `pos + t`.
4. **`TinyDecoder.forward`**. Position ids start at `cache.pos`, not at 0. Run every block with its layer index, then `cache.advance(t)`.
5. **`generate`**. Prefill the prompt once, then feed only the newest token each step. Without a cache, feed the whole sequence each step. Both must give the same tokens.
6. **Sampling rules**: `greedy`, `apply_temperature`, `top_k_filter`, `top_p_filter`, `min_p_filter`, and `sample` which chains them (temperature, then top-k, top-p, min-p).

Run the tests after each step. They check the mask by hand, compare your model with
`torch.nn.functional.scaled_dot_product_attention`, compare cached and uncached logits
(token by token and in uneven chunks), and compare sampled frequencies with the exact
filtered distributions.

## Run

```bash
uv run pytest tests/labs/test_l05_kv_cache_sampling.py                         # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l05_kv_cache_sampling.py     # your attempt
```

## Stretch goals

- Time `generate` with and without the cache for 200 new tokens and plot time per token against sequence length. Explain the shape of each curve.
- Compute the cache size in bytes for a 32B model with grouped-query attention (GQA) and 8 KV heads at 32k context. Then change the lab to GQA: store fewer KV heads and repeat them for the queries.
- Add a repetition penalty and a `stop_token` to `generate`.
- Batch two prompts of different lengths with left padding and an attention mask; check that the outputs equal unbatched decoding.
