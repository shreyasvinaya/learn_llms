# Course status · 19 December 2026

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
