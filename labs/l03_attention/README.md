# L03 · Attention, Multi-Head, GQA and RoPE

## Goal

Write the attention layer of a modern decoder from scratch: scaled dot-product attention
with a causal mask, multi-head attention, grouped-query attention (GQA) and rotary
position embeddings (RoPE). Your attention must match
`torch.nn.functional.scaled_dot_product_attention` to 1e-5.

## Read first

- **M06** — attention and the transformer block
- **M08** — positional encodings and RoPE
- **M09** — MHA, MQA, GQA and the KV cache

## Files

- `exercise.py` — your file. Every function that raises `NotImplementedError` is yours.
- `solution.py` — the reference. Look only when you are stuck.
- `tests/labs/test_l03_attention.py` — the tests.

## Steps

1. `causal_mask(seq_len)` — a lower-triangular bool matrix. `True` = "may attend".
2. `scaled_dot_product_attention(q, k, v, causal, mask)` —
   $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$, with `-inf` on blocked positions.
   Run `test_sdpa_*` until they pass.
3. `repeat_kv(x, n_rep)` — copy each KV head to `n_rep` consecutive query heads.
   The order matters: KV head 0 serves query heads `0..n_rep-1`.
4. `rope_cos_sin(seq_len, head_dim, base)` — the angle table $m\theta_i$,
   $\theta_i = b^{-2i/d}$.
5. `apply_rope(x, cos, sin)` — rotate each pair `(x[i], x[i + d/2])` by its angle
   (half-split pairing, as in GPT-NeoX and Hugging Face Llama). Careful: the code in
   M08 ("Code: RoPE in PyTorch") uses the RoFormer pairing `(x[2i], x[2i+1])`. Both
   give the same model up to a fixed permutation of the `wq`/`wk` rows, but the tests
   here expect half-split.
6. `MultiHeadAttention.forward` — project, split heads, RoPE on q and k, `repeat_kv`,
   attention, merge heads, output projection.

## Run

```bash
uv run pytest tests/labs/test_l03_attention.py -q                       # reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l03_attention.py -q   # your attempt
LAB_TARGET=exercise uv run pytest tests/labs/test_l03_attention.py -q -k rope   # one group
```

## What the tests check

- Hand-computed attention on a 1-query, 2-key example.
- Equality with `F.scaled_dot_product_attention` (causal, non-causal, bool mask,
  rectangular `T_q != T_k`).
- Finite-difference gradient check (`torch.autograd.gradcheck`) in float64.
- RoPE equals multiplication by $e^{i m\theta}$ in the complex plane, keeps norms,
  is the identity at position 0, and makes $\langle R_m q, R_n k\rangle$ depend only
  on $m - n$.
- MHA equals `torch.nn.MultiheadAttention` with the same weights.
- GQA/MQA with RoPE equals a reference built from `repeat_interleave` and the fused kernel.
- Future tokens never change past outputs.

## Stretch goals

- Add a KV cache: `forward(x, cache)` that appends new keys/values and uses RoPE with a
  position offset. Check that token-by-token decoding equals one full forward pass.
- Implement the interleaved RoPE pairing of the RoFormer paper (`(x[2i], x[2i+1])`) and
  show it equals the half-split version after a fixed permutation of `wq`/`wk` rows.
- Add QK-norm (RMSNorm on q and k per head, as in OLMo 2 and Qwen3) and check that the
  attention logits stay bounded when you scale `wq` by 100.
- Measure the KV-cache memory of MHA vs GQA(8) vs MQA for a 32k context at 40B scale.
