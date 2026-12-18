# Cross-device handoff · 18 December 2026

This is a work-in-progress snapshot of the local LLM course. The previous run
hit a usage limit. Resume from the files on main, without assuming any agents
or servers are running. The owner requested an as-is push, so the issues below
were left for the next pass.

## Start on another device

```bash
git clone https://github.com/shreyasvinaya/learn_llms.git
cd learn_llms
uv sync --frozen
uv run python app/server.py --port 8000
```

Open http://localhost:8000. Use the local Claude Code login for open answers
or self-grade with the rubric. Keep API keys out of the project. Browser study
progress transfers separately through Export/Import, never through Git.

Read curriculum.json for the lesson order and CONTENT_SPEC.md for the writing
and quiz rules. The target reader knows Python and some ML and wants to build
a 30–40B model from scratch across both modeling and data.

## What landed

- [x] Local study app with fixed quizzes, Claude grading, review deck and exams.
- [x] 38 lessons and 38 quizzes covering 21 modeling, 14 data and 3 core lessons.
- [x] The missing D04, D08 and D10 quizzes, D12–D14 lessons and quizzes, and O03 frontier reports are now present. O03 precedes the O02 capstone.
- [x] Three frontier research digests in research/ and edits across all 34 earlier lessons since draft 98d0502.
- [x] 16 labs with exercises, solutions and tests. Earlier runs reported all lab reviews complete. This snapshot includes extra regression tests.
- [x] MIT license and ignore rules for credentials and local progress.

## Next work in order

- [ ] Fix the 27 diagnostics from `uv run ty check --output-format concise`. All are in tests. Start with imports in tests/test_scripts.py and typing in the L01, L04, L07, L08 and L16 tests.
- [ ] Review `uv run ruff format --check .` findings in 39 files, including Markdown examples. Inspect the diff for unintended changes to teaching material.
- [ ] Finish the source and quiz audit. Check December 2026 claims against primary reports, especially DeepSeek V4 and Qwen3 in O03 and research/. Record which lessons were checked. The interrupted run left edits but no complete review record.
- [ ] Run `uv run python scripts/check_links.py` for lessons and quizzes. Check video titles and inspect blocked links manually. Check research links separately.
- [ ] Do a final consistency review across lessons, quizzes, lab examples and capstone. Update README.md from 37 to 38 lessons and include O03 in the study order and table.
- [ ] Smoke-test the site, wrong-answer feedback, review deck, export/import and a real Claude grade on the new device. A prior run reported successful live grading. This checkpoint did not repeat it.
- [ ] Repeat the checks below and scan for secrets before publishing further changes.

## Checkpoint review

| Command | Result |
| --- | --- |
| `uv run --frozen python scripts/validate_content.py` | 38/38 passed structural checks |
| `uv run --frozen pytest -q` | 359 passed |
| `bun test web/logic.test.js` | 29 passed |
| `uv run --frozen ruff check .` | Passed |
| `uv run --frozen ruff format --check .` | 39 files would change |
| `uv run --frozen ty check` | 27 diagnostics |

Structural checks do not establish factual accuracy or link availability.
