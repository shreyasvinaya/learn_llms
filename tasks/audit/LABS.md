# Lab audit (L01-L16)

Date: 2026-12-18. Scope: `labs/**`, `tests/labs/**`. I compared every README, exercise, solution and test with its lessons and CONTENT_SPEC.md.

## Checks run

- `uv run --frozen pytest -q tests/labs`: 318 passed (about 21 s).
- `uv run --frozen ruff check labs tests`: all checks passed.
- `uv run --frozen ty check .`: all checks passed.
- Solution doctests (`pytest --doctest-modules labs/*/solution.py`): 79 passed.
- `LAB_TARGET=exercise` on all 16 test files (not only 3): every failure is `NotImplementedError("TODO: ...")`. There are no import errors and no other exceptions. Two tests pass on the stub because they only test given code: `test_gqa_parameter_count` (L03) and `test_tied_embeddings` (L04).
- An AST check of the public API (exercise vs solution): signatures, classes and methods are the same in all 16 labs. Every stub raises `NotImplementedError("TODO: ...")`. One exception: L13 `exercise.py` does not define `EMAIL_RE`, `IP_RE` and `PHONE_RE`. This is on purpose, because the learner writes these regexes, and no test uses them.
- README "read first" IDs: all are correct lesson IDs. Each README covers goal, steps, read first, run commands and stretch goals.

## Fixes made

| Lab | File(s) | Problem | Fix |
|---|---|---|---|
| L02 | `solution.py`, `exercise.py`, `README.md`, `tests/labs/test_l02_bpe.py` | `encode(allowed_special=True)` was the default. With it, user text can produce control tokens. M05 ("Special tokens") teaches the opposite. | The default is now `False`. The docstring explains why. The README step 6 states the safe default. The class doctest shows `allowed_special=True`. Tests now pass `allowed_special=True` explicitly, and a new assertion checks that the default encodes specials as plain text. |
| L01 | `solution.py`, `exercise.py` | `Value.backward` sets grads to zero first. This is different from PyTorch accumulation, and the docstrings did not say so (M03 audit). | Added a one-line note to both docstrings. |
| L03 | `README.md` | Lesson descriptions were not exact (M06 is "Attention From Scratch", not "the transformer block"). It did not say which steps and tests belong to M06, or that `forward` needs `repeat_kv` (M06 audit). | Fixed the descriptions. Added a paragraph that maps steps to M06/M08/M09, and the M06-only `-k` command (10 tests pass on the solution). |
| L04 | `README.md` | Said M12 teaches "optimizers ... and clipping (AdamW ...)". AdamW, the schedule formulas and clipping are in M02. | M12 is now described as the pretraining recipe. M02 is added as optional reading. |
| L04 | `solution.py`, `exercise.py` | The `wsd_lr` docstring said the linear decay came from MiniCPM. | It now says WSD is from MiniCPM and the linear cooldown is one of the shapes Hägele et al. 2024 (arXiv:2405.18392) studied. |
| L06 | `solution.py`, `exercise.py` | Citation numbers were wrong. Leviathan et al. Theorem 3.5 is β = 1 − D_LK(p, q), not correctness. Correctness is Appendix A.1. α = Σ min(p, q) is Lemma 3.3 + Theorem 3.5 + Corollary 3.6, not Definition 3.1. I checked the arXiv PDF. | Fixed both docstrings. |
| L06 | `README.md` | "Choosing γ" is Section 3.5 (Theorem 3.8), not Section 3.4 (that section is arithmetic operations). The year was not the same as M19 (2022). | Changed to "Section 3.5 and Theorem 3.8". The citation is now "Leviathan et al., arXiv 2022, ICML 2023". |
| L07 | `solution.py` | A stray word "ponytail:" was in a code comment. | Removed it. |
| L10 | `README.md`, `tests/labs/test_l10_dpo.py` | Cited "paper eq. 8" for the DPO gradient. In arXiv:2305.18290, Eq. 8 is the reward projection f(r; π_ref, β). The gradient is unnumbered in Section 4 ("What does the DPO update do?"). | Fixed both. |
| L13 | `solution.py`, `exercise.py`, `tests/labs/test_l13_cleaning.py` | The Gopher symbol rule added `#` and ellipses into one ratio. The paper (A.1.1) says "a symbol-to-word ratio greater than 0.1 for either the hash symbol or the ellipsis". These are two separate ratios, and D03's table says the same. | The solution now uses `max(n_hash, n_ellipsis) / n_words > 0.1`. The docstrings quote the paper. The test now checks the hash limit (6/66 kept, 7/67 removed), the ellipsis limit, exactly 0.1 kept, and a mixed case (4 `#` + 4 ellipses in 68 words) that a combined count would wrongly remove. |
| L15 | `README.md` | The stretch goal said "200 characters on each side". GPT-3 Appendix C says "a 200 character window around it". It also discards pieces shorter than 200 characters and removes the document only if it splits into more than 10 pieces. | Rewrote the stretch goal to match Appendix C. |
| L15 | `solution.py`, `exercise.py` | `decontaminate` said `min_overlap=0` (drop on one hit) is "as in GPT-3". GPT-3 tried that first and then stopped using it. `build_index` said GPT-3 "similarly" pruned frequent n-grams, but GPT-3 pruned 13-grams that matched more than 10 *training documents*. | Both docstrings now state what GPT-3 actually did. |

I checked these citations in the primary PDFs and they are correct: Vaswani Eq. 1, RMSNorm Eq. 4, Shazeer 2020 Eq. 6, LoRA Eq. 3, Switch Eq. 4-6, DeepSeekMoE Eq. 12-14, DeepSeek-V3 §2.1.2, Loss-Free Balancing Algorithm 1, DeepSeekMath Eq. 4 and §4.1.2, ZeRO §3.1/§5 and Fig. 1 (120 GB), Kaplan §2.1, Gopher A.1.1 and Table A1 thresholds, C4 §2.2 rules, GPT-3 Appendix C, Llama 2 A.6, DPO Eq. 7.

## Checked, no change needed

- L05: The sampling order (temperature, top-k, top-p, min-p) and the filter math match M18. Learned absolute positions match M18 (fixed there by the M18 auditor).
- L07: The aux loss E·Σ f_i P_i with f over N·k assignments matches M11. The bias update matches Wang et al. Algorithm 1.
- L08 / L09 / L11 / L14 / L16: The math and the API match M15, D10, M17, D04 and M20. The L16 log-normal Poisson sampler and truncated backprop match M20.
- L09 sets the first label of every packed document to -100. This is in the README and the docstring. For ChatML data that token is `<|im_start|>`, so it is already masked. No lesson change is needed.
- L12: The `plan()` demo (36T tokens, $2.50/GPU-h, one data-parallel group) is different from the M13 worked example, but both are correct (M13 and O02 auditors already noted this in the lessons). The README numbers are correct: 7.08e24 FLOPs, 4.97M GPU-h, 101 days, $12.4M, 8 GiB KV cache.
- L13 `clean_document` does not call `c4_clean`. The lesson is now the same as this (D03 auditor).
- L13 uses NFKC on the text. D03 recommends NFC for stored text and already flags the difference.
- The `-q` in README run commands is cosmetic. I left it.

## Lesson changes needed (not edited by me)

1. **M05, "Special tokens"**: "Tokenizer libraries therefore encode special-token strings as plain text by default" is not true for Hugging Face `transformers`. Its `split_special_tokens` defaults to `False`, so `"<s>"` in input text becomes the special token (see the transformers tokenizer docs, `split_special_tokens`). `tiktoken` does raise unless you pass `allowed_special`. Suggested wording: "Some libraries make it explicit (`tiktoken` raises unless you pass `allowed_special`). Others, such as Hugging Face `transformers`, parse special-token strings by default, so you must escape user text or set `split_special_tokens=True`." Lab L02 now defaults to the safe behaviour.
2. **curriculum.json (lesson `labs` fields)**: These do not match `labs[].lessons`. L03 lists M08 and M09, but both have `labs: []`. L04 lists M10 and M12, but M10 has `[]` and M12 has only `["L12"]`. L09 lists D09, but D09 has `[]`. L13 lists D05, but D05 has `[]`. Because of this, M08, M09, M10, D05 and D09 have no `## Lab` section, and M12's `## Lab` names only L12. Either add the labs to these lessons (and add `## Lab` sections), or remove the lessons from the lab entries.

## Remaining notes (no action)

- L03 and L04 each have one test that passes on the stub, because it tests given `__init__` code. This is harmless.
- In L13 the exercise does not have the three regex constants. This is a small difference from "same public API", but it is on purpose and is documented in the README step 6.
