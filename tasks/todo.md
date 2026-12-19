# Course status · 19 December 2026

## Current pass: fix the review findings (A) and close the big gaps (B)

Source: the independent review of 19 December 2026 (54 confirmed, 20 partly confirmed, 0 refuted claims).

A. Fixes
- [x] Fixed the 17 errors in the review table (M13 K/V 1/4, overlap, NVLink, FSDP+TP snippet, MFU convention; D04 blake2b; M17 no pi_ref pass; M11 E/k; O02 Gantt; tokenizer timing; spike rules; minus-sqrt; README/O01 path; D05-q12; M17-q15; L12 activations).
- [x] One goodput factor (plan 0.80, range 0.75-0.85) in O02, M12, M13, M22. Capstone budget now has goodput, MFU 0.37, a sensitivity table, a reserved-cluster view, data-generation rows, staffing and a $/M-token serving example.
- [x] One spike decision tree (full in M22; M12 and O02 point to it).
- [x] MCQs rebalanced: correct option strictly longest in 60 of 384 (was 280 of 376). Absurd distractors replaced; duplicates M07-q07, M12-q01, D05-q18 rewritten.
- [x] Validator: WARN above 7,000 prose words, fail above 7,500; length-cue rule (40%); phase, prereq-cycle and lab-link checks; one Core video per lesson.
- [x] Trimmed M09, M12, M13, M14, M17, O03 to 7,400 words or less.
- [x] Review deck: right answers enter the deck (difficulty 3 -> box 2, 2 -> box 3, 1 -> box 4); mastery fades when a card is overdue by more than its interval.
- [x] Study path: 5 phases, cross-stream prereqs, studyOrder() drives Continue and next/previous. O01 lab goals match the real labs; 15-20 h/week, 300-500 h total; one Core video per lesson.
- [x] Reviewer follow-ups: M09 FlashAttention-2 wording, M12 muP snippet (Table 3 form only), M02 Newton-Schulz range, M18 clamp, L22 README.

B. New material
- [x] M22 · Running the Cluster (6,943 words, 35 checked links) and a 16-question quiz.
- [x] L17 parallelism (55 tests), L18 pretraining run (26), L19 FlashAttention/precision/profiling (51), L20 Muon/muP/IsoFLOP (37), L21 MLA/YaRN/quantization (34), L22 eval harness (28). Each test file runs in under 10 s. Each lab had an independent review with mutation tests.
- [x] GPU_ACCESS.md: Kaggle 2xT4, Colab, Modal, AMD, Tinker free tier, grants. Thinking Machines Tinker is a LoRA fine-tuning API (free tier, teaching grants need an instructor). White Circle is an AI safety company with no free GPUs.
- Measured: L18 on TinyStories (Apple GPU, 1,500 steps, 11M params): val loss 7.71 -> 1.76, 24k tokens/s, 18 min.

Open (not in this pass): fence 2026 release detail in callouts (review item 7), build-vs-adapt and release-engineering sections in O02, profiling/kernels section in M13, chaining L13-L15 into L18, and promoting lab stretch goals to graded parts.

Checks (19 December 2026): validator 39/39 OK (11 lessons warn above 7,000 words, none above 7,500); pytest 612 passed; bun 40 passed; ruff and ty clean; exercise mode fails only with NotImplementedError in all 22 labs; links 736 + 67 checked, 0 failed.


All 38 lessons, 38 quizzes, 16 labs and 3 research digests are fact-checked.
The audit record is in [tasks/audit/INDEX.md](audit/INDEX.md), with one file per
lesson and digest, plus CROSS-LESSON.md and LABS.md.

## Start on another device

```bash
git clone https://github.com/shreyasvinaya/learn_llms.git
cd learn_llms
uv sync --frozen
uv run python app/server.py --port 8000
```

Open http://localhost:8000. Open answers are graded with the local Claude Code
login; without it, self-grade with the rubric. Keep API keys out of the project.
Study progress moves between devices through Export/Import, never through Git.

## Done in this pass

- [x] Fixed the 27 ty diagnostics. Added type annotations to every test function. `ty check` is clean.
- [x] Ruff format: Python files are formatted. Markdown is excluded in `pyproject.toml` because lesson snippets use hand-aligned teaching comments.
- [x] Source and quiz audit: 41 items (38 lessons + 3 digests), 1,895 claims checked, 396 fixes kept. Every item had a second, independent review: 3 changes reverted, 42 adjusted, 58 more errors found and fixed. Then a cross-lesson pass, a lab pass and a final critic.
- [x] Links: 559 lesson/quiz links and 182 research links resolve. `check_links.py` now checks YouTube videos with embedding disabled through the watch page, so the 19 Stanford lectures show as OK.
- [x] Consistency: facts made to agree across lessons (dates, sizes, z-loss, RoPE base in the capstone, token budgets). Labs fixed in 11 places (L02 safe special-token default, L13 Gopher symbol rule, citations). Lab links in `curriculum.json` now go both ways, with new `## Lab` sections in M08, M09, M10, M12, D05, D09.
- [x] README: 38 lessons, O03 before O02 in the study order and table.
- [x] Smoke test: home, quiz wrong-answer feedback, review deck, export, import, exam builder and a live Claude grade (M06-q14, 11 s) all work.
- [x] Secret scan of the diff and new files: clean.

## 2026 update (19 December 2026)

- [x] 8 research sweeps (open models H1 and H2, closed models, architecture and systems, post-training, data, eval and safety, Sep-Dec 2026) found 224 items; a fact-checker checked each against its source and kept 223. List: [audit/2026-update/findings.json](audit/2026-update/findings.json).
- [x] One writer per lesson added the checked items plus its own finds, rewrote stale "latest" claims and updated quizzes: about 500 items added, about 260 stale passages fixed, 113 quiz changes. Every lesson had an independent reviewer.
- [x] The three research digests now include the new findings (97, 86 and 52 added).
- [x] A cross-lesson pass made dates and numbers agree, and O01, O02 and O03 now reflect the main 2026 changes. A gap-fill pass added 7 missing late-2026 items and deepened M04, M06, M07, M09 and D02.
- Records: [audit/2026-update/INDEX.md](audit/2026-update/INDEX.md).
- Open: no lesson grew past 7,000 prose words in this update (a trim pass with review fixed the ones that did). 18 lessons were already above 7,000 before it and still are, none larger than before; decide whether to split or trim them. Some items rest on model cards whose reports are not out yet.

## Open items for a human

See "Open items for a human" in [audit/INDEX.md](audit/INDEX.md). In short:
sources that disagree with themselves (GLM-5 layers, Qwen4 context, Mistral
Large 4 GPUs, NSA tokens), a few author judgements in O01, author-measured
numbers in D14, and two lessons above 7,000 words by `wc -w` (the validator
passes them).

## Checks

| Command | Result |
| --- | --- |
| `uv run --frozen python scripts/validate_content.py` | 38/38 OK |
| `uv run --frozen pytest -q` | 361 passed |
| `bun test web/logic.test.js` | 29 passed |
| `uv run --frozen ruff check .` | Passed |
| `uv run --frozen ruff format --check .` | 72 files formatted |
| `uv run --frozen ty check` | Passed |
| `uv run --frozen python scripts/check_links.py` | 707 links, 0 failed; ifm.ai blocks scripts, LessWrong rate-limits |
| `uv run --frozen python scripts/check_links.py research/*.md` | 423 links, 0 failed |
| `LAB_TARGET=exercise` on all 16 labs | Fails only with `NotImplementedError` |
