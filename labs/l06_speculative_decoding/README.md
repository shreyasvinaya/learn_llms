# L06 · Speculative Decoding

## Goal

Implement speculative sampling (Leviathan et al., arXiv 2022, ICML 2023; Chen et al., 2023). A small
*draft* model proposes `gamma` tokens. The big *target* model checks all of them in one
forward pass. A rejection rule keeps some of them and fixes the first bad one. You will
prove three facts with tests:

1. With greedy decoding the output is identical to the target's own greedy output.
2. With sampling the output distribution is exactly the target's distribution.
3. The measured acceptance rate matches the theory `alpha = sum_x min(p(x), q(x))`, and tokens per target call match `(1 - alpha^(gamma+1)) / (1 - alpha)`.

The "models" are bigram tables (`BigramLM`) so the tests are fast. Any callable that maps
token ids of shape `(L,)` to logits of shape `(L, vocab)` works.

## Read first

- **M19** · Speculative Decoding and Fast Generation (main lesson)
- **M18** for the KV cache and why decoding is memory-bound.

## Files

- `exercise.py` — your file. Fill in every `NotImplementedError("TODO: ...")`. Hints are in the docstrings under "Notes".
- `solution.py` — the reference.
- Tests: `tests/labs/test_l06_speculative_decoding.py`.

`BigramLM`, `random_bigram`, `probs_from_logits`, `autoregressive_generate` and `SpecStats` are given.

## Steps

1. **`residual_distribution(p, q)`**: `norm(max(0, p - q))`. Check the identity `min(p, q) + (1 - alpha) * residual = p` on paper first. It is the whole proof.
2. **`rejection_sample(p, q, drafts)`**: accept draft `x_i` with probability `min(1, p_i(x_i) / q_i(x_i))`. At the first rejection, sample from the residual and stop. If all are accepted, sample one bonus token from the last row of `p`.
3. **`speculative_step`**: draft `gamma` tokens one at a time, call the target **once** on `seq + drafts`, take its last `gamma + 1` rows as `p`, then call `rejection_sample`.
4. **`speculative_generate`**: loop until you have `max_new_tokens`, fill in the `SpecStats` counters, cut off the overshoot.
5. **`expected_acceptance_rate`** and **`expected_tokens_per_step`**: the formulas from the paper.

## Run

```bash
uv run pytest tests/labs/test_l06_speculative_decoding.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l06_speculative_decoding.py   # your attempt
```

## Stretch goals

- Plot measured tokens per step against `gamma` for three draft qualities (noise 0.5, 1.5, 3.0 in the test helper `noisy_copy`). Find the best `gamma` when a draft call costs 10% of a target call (Leviathan et al., Section 3.5 and Theorem 3.8).
- Use the L05 `TinyDecoder` as target and a 1-layer copy as draft (`lambda s: model(s[None])[0]`). Then add KV caches and roll back the target cache after a rejection.
- Replace the draft model with n-gram prompt lookup (copy the continuation of the last matching n-gram from the prompt). Measure acceptance on a repetitive prompt.
- Read about EAGLE-style draft heads and multi-token prediction (MTP) in M19, and explain why their drafts get higher acceptance than a separate small model.
