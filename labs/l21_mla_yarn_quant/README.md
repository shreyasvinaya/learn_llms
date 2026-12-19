# L21 · MLA, YaRN and Quantization

## Goal

Build three inference tricks that a 30-40B model uses to save memory, and check each one
against an independent reference.

1. **MLA** (multi-head latent attention, DeepSeek-V2, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)).
   Each token is squeezed into one small **latent** vector `c_kv` (size `d_c`) plus one
   **RoPE key** `k_rope` (size `d_rope`) that all heads share. Only these two are cached.
   You run attention two ways: **naive** (rebuild every head's key and value from the
   latent) and **absorbed** (fold the up-projections into the query and output weights,
   then attend directly over the latents). Both must give the same output, for a prefill
   and for six one-token decode steps. You also write the KV-cache size formula for MHA,
   GQA, MQA and MLA.
2. **YaRN** (Peng et al. 2023, [arXiv:2309.00071](https://arxiv.org/abs/2309.00071)).
   Stretch RoPE to a longer context. Fast RoPE pairs stay as they are, slow pairs are
   slowed by the scale factor `s`, and a ramp blends the pairs in between. Logits get a
   small boost, the **attention factor**. For comparison you also build **position
   interpolation** (PI, [arXiv:2306.15595](https://arxiv.org/abs/2306.15595)) and
   **NTK-aware** base scaling.
3. **Weight quantization**. Store weights as INT8 or INT4 codes with one **scale** per
   **group** of 32, 64 or 128 weights. Add a **zero point** option (asymmetric
   quantization, Jacob et al. 2018, [arXiv:1712.05877](https://arxiv.org/abs/1712.05877)),
   pack two INT4 codes into one byte, and measure how much the loss of a small trained
   model goes up. Then pick which layers stay in full precision to meet a loss budget.

Everything runs on a laptop CPU in about 3 seconds.

## Read first

- **M09** · Efficient Attention: "Multi-head latent attention (MLA)" and the KV-cache worked examples.
- **M08** · Positional Encoding and Long Context: "RoPE in detail", "Partial RoPE and decoupled RoPE" and "Context extension".
- **M18** · Inference: "The size formula" and, under "Quantization", "The basic recipe: scales and groups".

## Files

- `labs/l21_mla_yarn_quant/exercise.py`: your file. Fill in every function that raises
  `NotImplementedError`.
- `labs/l21_mla_yarn_quant/solution.py`: the reference.
- `tests/labs/test_l21_mla_yarn_quant.py`: the tests (34).

Given: RoPE helpers (`rope_inv_freq`, `rope_tables`, `apply_rope_tables`, `apply_rope`),
`MLAConfig`, `MLAParams`, `init_mla_params`, `AbsorbedMLA`, `causal_mask`,
`fake_quantize`, the tiny model `TinyLM` with `make_lm_data`, `train_tiny_lm`,
`eval_loss` and `linear_layer_names`.

**RoPE pairing.** This lab rotates interleaved pairs `(x[2i], x[2i+1])`, as in the M08
code. Lab L03 uses the half-split pairing. Both work; do not mix them in one model.

**Shapes.** MLA functions take one sequence, no batch: hidden states `h` are `(T, d_model)`.
Cache slot `j` holds the token at position `j`.

## Steps

### Part 1 · MLA

1. `mla_compress(p, cfg, h, pos)`: return `c_kv` `(T, d_c)` and `k_rope` `(T, d_rope)`.
   The latent must not depend on position. The RoPE key must.
2. `mla_attention_naive(...)`: build each head's key as `[content key ; shared RoPE key]`,
   and each head's query as `[content query ; RoPE query]`. Use causal softmax attention
   with scale `1/sqrt(d_head + d_rope)`, then the output projection. The test compares
   it with `torch.nn.functional.scaled_dot_product_attention` on full MHA tensors.
3. `absorb_weights(p, cfg)`: build `w_q_lat` `(n_heads, d_c, d_model)` and `w_o_lat`
   `(d_model, n_heads, d_c)`.
4. `mla_attention_absorbed(...)`: the same output as step 2, computed over the latents.
   It gets only `AbsorbedMLA`, so it cannot use `W_UK` or `W_UV`.
5. `kv_cache_bytes_per_token(kind, n_layers, ...)`: bytes per token for `"mha"`, `"gqa"`,
   `"mqa"`, `"mla"`. The tests check the lesson numbers: 256 KiB for Qwen3-32B
   (GQA-8), 70,272 bytes for DeepSeek-V3 (MLA, `d_c = 512`, `d_rope = 64`, 61 layers).

### Part 2 · YaRN

6. `pi_inv_freq` and `ntk_aware_inv_freq`.
7. `yarn_ramp(r, alpha, beta)`, then `yarn_inv_freq(d_rot, base, s, original_max_pos)`.
8. `yarn_attention_factor(s)` and `yarn_rope_tables(...)`.

The tests check: fast pairs unchanged, slow pairs divided by `s`, a monotone ramp, a
match with the paper's equations written out in the test, the M08 counts (24 kept, 24
divided, 16 blended for a 32k-to-128k extension), and plain RoPE at `s = 1`.

### Part 3 · Quantization

9. `quantize_symmetric` and `dequantize_symmetric`. Every element must satisfy
   `|w - w_hat| <= scale / 2`.
10. `quantize_asymmetric` and `dequantize_asymmetric`. `0.0` must come back exactly.
11. `pack_int4` and `unpack_int4` (layout in the docstring).
12. `quantize_model(model, bits, group, keep)`: a quantized **copy**. The input model
    must not change.
13. **Open-ended.** `choose_high_precision_layers(model, x, y, bits, group, budget)`:
    choose which linear layers stay in full precision, so INT4 with group 128 raises the
    validation loss by at most `budget = 0.0125` nats. You may keep at most half of the
    linear weights. Any strategy that meets both limits passes. The test grades your
    choice with its own quantizer.

## Run

```bash
uv run pytest tests/labs/test_l21_mla_yarn_quant.py -q                      # reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l21_mla_yarn_quant.py -q  # your attempt
```

## Hints

Read these only if you are stuck. They give the formulas step by step.

<details>
<summary>MLA: compress and naive attention</summary>

- `c_kv = h @ p.w_dkv.T`. `k_rope = apply_rope(h @ p.w_kr.T, pos, rope_inv_freq(cfg.d_rope, cfg.rope_base))`.
- Queries: `q_c = (h @ p.w_q.T).view(T, H, d_head).transpose(0, 1)`; the RoPE query is the
  same with `w_qr` and `d_rope`, then `apply_rope` at the query positions.
- Keys and values per head: `k_c = einsum("hdc,sc->hsd", p.w_uk, c_kv)`, `v` the same with `w_uv`.
- Scores: `q_c @ k_c.transpose(-1, -2) + q_r @ k_rope.T`. The second term broadcasts the
  one RoPE key over all heads. Divide by `sqrt(d_head + d_rope)`, set
  `~causal_mask(pos, S)` to `-inf`, softmax over the last dim.
- Output: `(probs @ v)` is `(H, T, d_head)`; transpose to `(T, H * d_head)` and apply `w_o`.
</details>

<details>
<summary>MLA: absorption</summary>

- Logit for head `i`: `q_i · (W_UK_i c) = (W_UK_i^T q_i) · c`. With `q_i = W_Q_i h`, the
  query-to-latent map is `W_UK_i^T W_Q_i`: `einsum("hdc,hdm->hcm", p.w_uk, p.w_q.view(H, d_head, d_model))`.
- Output: `W_O[:, head i] (W_UV_i o_lat_i) = (W_O[:, head i] W_UV_i) o_lat_i`:
  `einsum("mhd,hdc->mhc", p.w_o.view(d_model, H, d_head), p.w_uv)`.
- Absorbed attention: `q_lat = einsum("hcm,tm->htc", a.w_q_lat, h)`; scores
  `q_lat @ c_kv.T + q_r @ k_rope.T`, same scale and mask; `o_lat = probs @ c_kv`;
  output `einsum("mhc,htc->tm", a.w_o_lat, o_lat)`.
- Why it saves memory bandwidth: every head reads the same `(S, d_c)` latents, like MQA.
</details>

<details>
<summary>KV-cache bytes</summary>

- MHA: `2 · L · n_heads · d_head · b`. GQA: `2 · L · n_kv_heads · d_head · b`. MQA: `2 · L · d_head · b`.
- MLA: `L · (d_c + d_rope) · b`. No factor 2 (the latent serves as both K and V source)
  and no head count.
</details>

<details>
<summary>YaRN, PI and NTK-aware</summary>

- PI: `theta_i / s`.
- NTK-aware: new base `b' = b · s^(d/(d-2))`, then plain `rope_inv_freq(d, b')`.
- Ramp: `gamma(r) = clamp((r - alpha) / (beta - alpha), 0, 1)`.
- Turns per pair: wavelength `lambda_i = 2π / theta_i`, so `r_i = L / lambda_i = L · theta_i / (2π)`.
- New frequency: `(1 - gamma(r_i)) · theta_i / s + gamma(r_i) · theta_i`.
- Attention factor: `0.1 · ln(s) + 1` for `s > 1`, else `1.0`. Multiply both cos and sin
  by it, so a logit `q · k` is multiplied by its square, `1/t`.
</details>

<details>
<summary>Quantization</summary>

- Groups: `wg = w.reshape(-1, group)` gives runs of consecutive values along each row.
- Symmetric: `q_max = 2^(bits-1) - 1`; `scale = wg.abs().amax(dim=1, keepdim=True) / q_max`
  (clamp it away from 0); `q = round(wg / scale).clamp(-q_max, q_max).to(torch.int8)`.
- Dequantize: `(q.to(scale.dtype) * scale).reshape(shape)`.
- Asymmetric: `lo = min(wg.amin(1), 0)`, `hi = max(wg.amax(1), 0)`,
  `scale = (hi - lo) / (2^bits - 1)`, `zero = round(-lo / scale)`,
  `q = clamp(round(wg / scale) + zero, 0, 2^bits - 1)`; dequantize `(q - zero) · scale`.
- Packing: convert to `int16`, take `& 0xF` of the even and odd elements, combine
  `low | (high << 4)`, cast to `uint8`. Unpacking: `byte & 0xF` and `(byte >> 4) & 0xF`,
  subtract 16 where the nibble is `>= 8`, interleave back with `stack(..., dim=-1).flatten(-2)`.
- `quantize_model`: `copy.deepcopy`, then under `torch.no_grad()` copy
  `fake_quantize(weight, ...)` into each `nn.Linear` weight not in `keep`.
- Open-ended: measure how much the loss drops when you keep each layer, and compare
  that with the layer's size. The small `head` layer is cheap to keep.
</details>

## Stretch goals

- **The reference-code YaRN ramp.** Hugging Face's `_compute_yarn_parameters` and
  DeepSeek-V3's `inference/model.py` put the ramp on the *pair index*, not on `r`: the edges are
  `i(n) = d · ln(L / (2π n)) / (2 ln b)` for `n = beta_fast = 32` (floored) and
  `n = beta_slow = 1` (ceiled), with a linear ramp in `i` between them. Expected for the
  M08 example (`d = 128`, `b = 10^6`, `L = 32,768`, `s = 4`): edges 23 and 40, the same
  24 / 24 / 16 split, but inside the band the frequencies differ by up to 71% (pair 32:
  factor 0.603 with the index ramp, 0.352 with the paper's ramp). DeepSeek-V3's code
  also applies the attention factor as `softmax_scale * mscale^2` instead of scaling
  cos and sin. Why must MLA do it this way? (Hint: in MLA only the `d_rope` part of the
  logit goes through RoPE.) DeepSeek-V2 used a different fit, `0.0707 ln(s) + 1` in place
  of `0.1 ln(s) + 1` (V2 paper, Sec. 3.1.4); V3's config sets `mscale_all_dim = 1.0`,
  which gives the plain `0.1 ln(s) + 1`.
- **Asymmetric INT4 on the tiny model.** Call `quantize_model(..., symmetric=False)`.
  Expected with seed 0 (validation loss 1.007 nats, perplexity 2.74): symmetric INT4
  raises the loss by 0.0098 (group 32) and 0.0194 (group 128); asymmetric by about 0.0057
  and 0.0091. Why does the zero point help even though the weights are centered near 0?
- **KV budget for your own 30-40B design.** With 64 layers at 128K context in BF16:
  GQA-8 with `d_head = 128` needs 32 GiB per sequence; MLA with `d_c = 512`,
  `d_rope = 64` needs 9 GiB. Add an FP8 cache and count how many 128K users fit on one
  80 GB GPU next to INT4 weights (M18 gives 16.9 GB for a 32B model).
- **Bits per weight.** Compute `bits + 16 / group` for each setting you tried and plot the
  loss change against it. Where is the knee?
