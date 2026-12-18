# Content audit index · 2026-12-18

Scope: 38 lessons (content/**/*.md), their quizzes (quizzes/*.json), 3 research digests (research/*.md), labs (LABS.md) and cross-lesson consistency (CROSS-LESSON.md).

Completeness: every lesson and every digest has a record. No record is missing. No record is thin: the smallest first pass checked about 32 claims (M03, D14), and every record has a second review. "Changes kept" counts the bullets under "## Changed" in each record; the notes give what the second review reverted, adjusted or added.

| ID | Claims checked | Changes kept | Open items |
|---|---|---|---|
| O01 | ~60 (55 + 12 spot-checks) | 10 of 11 (1 reverted: V4 replaced the V3.2 mixed RL stage) | 2 (author judgement, framing) |
| O02 | ~45 (40 + 12) | 5 (2 adjusted) | 2 (Olmo 3 vs 3.1 wording; Llama 3 / V3 / K2 numbers not re-fetched) |
| O03 | ~65 + 14 re-checks + 12 | 11 + 1 new quiz fix (2 adjusted) | 3 (Mistral Large 4 GPU count card vs report; K2 Thinking month; K3.1 Pro / MiniMax-M3/M4 scope) |
| M01 | ~45 (38 + 10) | 9 (1 adjusted) | 0 |
| M02 | ~42 + 12 + 14 | 12 (2 adjusted) | 1 (word count by wc -w) |
| M03 | ~32 + 8 + 12 | 8 + 1 new fix (1 adjusted) | 1 (DeepSeek-V4 arXiv ID vs date) |
| M04 | ~40 + 9 + 12 | 9 (3 adjusted) | 0 |
| M05 | ~50 (46 + 14) | 9 (1 adjusted) + 1 critic fix | 0 (lab L02 default fixed in LABS; lesson special-token claim fixed by critic) |
| M06 | ~42 (39 + 10) | 5 (1 adjusted) | 0 |
| M07 | ~41 + 8 + 10 | 8 (1 adjusted) | 0 |
| M08 | 47 | 7 | 0 |
| M09 | ~47 + 7 + 14 | 7 (1 adjusted) | 3 (NSA 260B vs 270B; Gemma 4 37.5% source; GLM-5 80 vs 78 layers) |
| M10 | ~42 + 10 + 9 | 9 (2 adjusted) | 2 (Muse Glimmer 1.4B gate params computed; RMSNorm dtype) |
| M11 | ~41 + 5 + 12 | 5 + 2 added | 2 (video durations; Mistral Large 4 month) |
| M12 | ~40 + 13 + 10 | 13 (9 lesson, 4 quiz) | 1 (7,836 words by wc -w) |
| M13 | ~45 (44 + 11) | 8 | 2 (Llama 3 Table 5 30.1% vs 35.3%; FSDP2+TP snippet not run) |
| M14 | ~47 + 12 + 10 | 12 (1 adjusted) | 3 (5-15% decay rule; Mistral 1/10 rehearsal; Qwen4 1,048,576 vs 1,000,000) |
| M15 | ~45 + 8 + 12 | 8 (1 adjusted) | 1 (0.3-0.5 nats overfit rule has no source) |
| M16 | ~45 (39 + 12) | 8 (1 adjusted) | 0 |
| M17 | ~40 + 8 + 10 | 8 + 1 new fix (2 adjusted) | 1 (R1 Nature numbers not re-fetched; the V4 RL-context item is fixed) |
| M18 | 36 claim groups + 7 + 10 | 7 (1 adjusted) | 1 (video durations, CS336 L10 lecturer) |
| M19 | ~37 + 6 + 12 | 6 + 1 new fix | 0 (L06 year now consistent, fixed in LABS) |
| M20 | ~45 + re-checks | 13 (4 adjusted) | 3 (Huginn strict/flexible; Muse Glimmer HF org; Llama 4 / Transfusion / Janus-Pro not re-fetched) |
| M21 | 61 + re-checks | 6 (1 adjusted) | 1 (RSP v3 "CB-1/CB-2" labels) |
| D01 | ~45 (43 + 10) | 5 (1 adjusted) | 0 |
| D02 | ~45 + re-checks | 6 (1 restored, 1 adjusted) | 1 (Thomson Reuters v. Ross opinion text not read) |
| D03 | ~50 (44 + 9) | 7 | 0 |
| D04 | ~45 (42 + 9) | 10 (1 reverted, 1 adjusted) | 1 (FinePDFs 105 vs 106 snapshots) |
| D05 | 46 + re-checks | 15 (1 adjusted) + 1 new fix | 0 |
| D06 | 55 + re-checks | 8 | 0 |
| D07 | ~45 (40 + 12) | 10 (1 adjusted) | 0 |
| D08 | ~48 + re-checks | 9 (1 adjusted) | 0 |
| D09 | ~47 + re-checks | 7 (2 adjusted) | 0 (Kimi K3 "four stages" in the data digest is fixed) |
| D10 | ~47 (45 + 9) | 9 + 1 new fix | 0 |
| D11 | ~50 (49 + 10) | 15 (1 adjusted) | 1 (CS336 Lecture 15 content) |
| D12 | ~60 (50 + 14) | 10 (2 adjusted) + 2 new fixes | 0 |
| D13 | 45 + 16 | 13 (2 adjusted) | 1 ("GDM EVALS" canary only from snippets) |
| D14 | ~45 (32 + 12) | 7 (2 adjusted) | 2 (own measurements not reproducible; egress price) |
| R-ARCH | 52 + 9 + 9 | 9 (1 restored) + 1 new fix | 2 (Mistral Large 4 49B vs 52B on card; month labels for V3.1, Qwen3-Next, K2 Thinking; "Next Olmo" secondary only) |
| R-DATA | ~70 (50 + 12 + diff) | 17 (2 adjusted) | 2 (Bartz June 2025 ruling only via Bloomberg Law; no Qwen3.6 / Mistral Large 3 reports) |
| R-POST | ~60 + 17 + 14 | 16 (1 partly reverted, 2 adjusted) | 3 (METR Nov 2026 update secondary; K2 Thinking month; K3 sec 5.3.2 not read in full) |
| CROSS-LESSON | entity grep over all files | ~16 harmonization edits | see below |
| LABS | 16 labs, 318 tests, doctests, API diff | 12 lab fixes | 1 (curriculum.json lab fields) |

## Open items for a human

Facts that the sources do not settle:

1. GLM-5 layer count: paper says 80, HF config `num_hidden_layers` is 78. Lessons use 80 (M09, CROSS-LESSON).
2. Qwen4 native context: config 1,048,576, README "1,000,000 tokens". Lessons use 1,048,576 (M14, CROSS-LESSON).
3. Mistral Large 4: card says 3,800 GPUs and "49B active" in one place; report says 3,840 GB200 and 52B. Lessons use the report (O03, R-ARCH). Release month not on the card; lessons say "2026" (M11).
4. Kimi K2 Thinking release month (Nov 2025) has no dated primary source (O03, R-ARCH, R-POST).
5. DeepSeek-V4 arXiv ID 2606.19348 vs its v1 date 26 Apr 2026 (M03, R-POST). arXiv serves this ID with this date.
6. Llama 3 Table 5 prints "Faulty GPU" 30.1%, but 148 / 419 = 35.3% (M13). Add a note?
7. NSA training tokens: 260B (intro) vs 270B (Sec 4.1). Lesson keeps 270B (M09).
8. FinePDFs: 105 snapshots vs 106 dumps on the same card. Lesson keeps 105 (D04).
9. OLMo 2 z-loss: Table 1 and configs 1e-5, Sec 3.3.3 1e-4. Lessons now say both (M10, M12, CROSS-LESSON).
10. Huginn GSM8K CoT 34.80 / 42.08: the paper does not say which rule gives which (M20).
11. Date labels with two true values: Qwen3 Apr vs May 2025; Qwen3.5 16 vs 17 Feb 2026; Qwen4 3 vs 4 Dec 2026; DCLM-Baseline 3.8T vs 4T (CROSS-LESSON).

Claims with no primary source (keep, soften or drop):

12. "A 30-40B model in 2026 is far stronger than 2023 GPT-4-class models on reasoning" and "packaging changed three times in 18 months" (O01): author judgement.
13. ~~"5-15% of steps" for the LR decay (M14).~~ Resolved: M14 and its quiz now cite OLMo 2 (about the last 5-10% of training FLOPs).
14. Mistral Large 4 "1/10 of pretraining rehearsal" read as a 1/10 replay rate (M14).
15. ~~"Training loss below ~0.3-0.5 nats/token signals overfitting" (M15).~~ Resolved: removed the threshold; M15 now says to watch the train/validation gap.
16. "GDM EVALS" canary variant: only search snippets (D13).
17. METR 20 Nov 2026 update: secondary only, marked (R-POST). "Next Olmo (72.6B MoE)": secondary only, marked (R-ARCH). Bartz June 2025 fair-use ruling: only Bloomberg Law, marked "reported" (R-DATA).
18. D14 zstd ratios, tiktoken 19.5 MB/s and Trafilatura 47 ms/page are the author's own measurements; the sample is not in the repo. Egress price $0.05-0.09/GB not checked against AWS.
19. M10: Muse Glimmer 30B 1.4B gate parameters is a computation (it gives the report's 25.16B exactly).

Not re-checked (low risk):

20. DeepSeek-R1 Nature numbers (lr 3e-6, KL 0.001, clip 10, 1,700 steps, 77.9%): nature.com blocked the second review (M17).
21. Video durations in M11 and M18, the CS336 Lecture 10 lecturer (M18), the CS336 Lecture 15 content (D11).
22. Thomson Reuters v. Ross opinion (29 Sep 2026) text, under seal (D02). Anthropic RSP v3 "CB-1/CB-2" labels (M21).
23. Llama 4 early fusion, Transfusion, Janus-Pro (M20); Llama 3 / DeepSeek-V3 / Kimi K2 headline numbers (O02); month labels for DeepSeek-V3.1, Qwen3-Next (R-ARCH); Kimi K3 sec 5.3.2 (R-POST); Muse Glimmer HF org ownership (M20).

Structure and scope:

24. ~~curriculum.json lab fields disagree with `labs[].lessons`.~~ Resolved: M08 and M09 now list L03, M10 and M12 list L04, D09 lists L09 and D05 lists L13, each with a `## Lab` section saying which part of the lab it covers.
25. Word counts by `wc -w` exceed 7,000 for M02 (7,515) and M12 (7,836). The validator counts prose only and passes both. Decide if cuts are needed.
26. O03 scope gap: Kimi K3.1 Pro and MiniMax-M3/M4 are only touched briefly.
27. Token budget wording differs by purpose (data lessons 10-20T, M12 5-15T, O02 plans 15T). All include 15T (CROSS-LESSON).
28. ~~README.md lesson count.~~ Resolved: README says 38 lessons and puts O03 before O02.

Closed since the per-lesson records (no action): M01 "virtually" -> "effectively eliminates"; D02 Common Corpus license metadata; research data digest Kimi K3 "four-stage curriculum"; DeepSeek-V4 8K/128K/384K now "evaluation" windows in O01, O03, M15, M17; L02 `allowed_special` default; L06 Leviathan year; M05 special-token sentence (critic, below).

## Critic re-checks

Five high-risk changes from `git diff -- content quizzes research`, checked again in the primary source:

1. **O03, MiniMax-M2 attention ablation (numbers swapped by the audit: τ²-Bench telecom "21.0 vs 32.5").** MiniMax-M2 report Table 3 (SFT): full attention 32.5, hybrid SWA 21.0; SWE-verified 54.7 vs 50.2; Table 2: MMLU 85.5 vs 85.6, RULER-128K CWE 90.0 vs 72.0. The lesson gives hybrid first in every pair, so the swap is correct. Note: in the same table the hybrid wins on τ²-Bench retail (67.5 vs 62.3), XBench-ds and IFBench, so "lost badly ... on agentic tasks" is true only for the benchmarks it names. Kept. Source: https://arxiv.org/html/2605.26494
2. **D13, Wu et al. 2025 partial-prompt completion (new numbers).** Table 2, 60% prefix, greedy: MATH-500 54.60%, AMC 42.17%, AIME 2024 20.00%, AIME 2025 0.00%. Matches the lesson. Source: https://arxiv.org/html/2507.10532v3
3. **D11, UltraFeedback human agreement (60.8% -> 58.1%).** Table 4: GPT-4 vs annotators 59.2 / 60.8 / 59.1 (average 59.7%); annotator pairs 58.1%, 54.7%, 55.4%. So humans with each other are 54.7-58.1%, and 60.8% was a GPT-4 value. The fix is correct. Source: https://arxiv.org/html/2310.01377
4. **D05, data-poisoning worked example (1,000 -> 1,680 tokens per document, 0.00016%).** Anthropic: "250 malicious documents (roughly 420k tokens, representing 0.00016% of total training tokens)" for models up to 13B trained at 20 tokens per parameter. 420,000 / 250 = 1,680 and 420,000 / 2.6e11 = 1.6e-6. Correct. Source: https://www.anthropic.com/research/small-samples-poison
5. **M02, Llama 3 405B warmup (32B -> about 64B tokens).** Llama 3 Sec 3.4.1: 8,000 warmup steps, initial batch 4M tokens at 4,096, doubled to 8M at 8,192 after 252M tokens, 16M after 2.87T. 63 steps x 4M + 7,937 x 8M = about 63.7B tokens. Correct. Source: https://arxiv.org/abs/2407.21783

Also recomputed (no source needed): M17 GRPO step 8.3 + 5.5 + 11.4 = 25.2 min, with extra forwards 4N vs training 6N (8.3 x 4/6 = 5.5); 1,000 steps = 17.5 days. M12 OLMo 3: 9.5 x 512 x 24 + 35 x 1,024 x 24 = 0.977M GPU-hours vs 0.72M at 41% MFU, a 35% gap. Both correct.

Critic fix (open item from LABS.md, not done by any owner):

- content/modeling/M05-language-modeling-tokenization.md, "Special tokens": "Tokenizer libraries therefore encode special-token strings as plain text by default, or make it explicit (`tiktoken` ...)" -> "Libraries differ here. `tiktoken` raises an error unless you pass `allowed_special`. Hugging Face `transformers` parses special-token strings in the input by default (`split_special_tokens=False`), so you must escape user text or set `split_special_tokens=True`." The transformers docs: `split_special_tokens` "defaults to `False`", and then `tokenizer.tokenize("<s>")` gives `['<s>']`. Source: https://huggingface.co/docs/transformers/main_classes/tokenizer

Checks after the fix:

- `uv run --frozen python scripts/validate_content.py`: 38 OK, 0 failures.
- `uv run --frozen pytest -q`: 359 passed.
