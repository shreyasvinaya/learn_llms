# Plan: Build-Your-Own-LLM study guide

Decisions (from user, 2026-12-18): local site in repo; fixed answers + Claude-graded free answers via the
Claude Code CLI (no API key); reader knows Python + ML; small runnable labs.

## Scaffold (main thread)
- [x] curriculum.json — 37 lessons (2 core, 21 modeling, 14 data), 16 labs, scope per lesson
- [x] CONTENT_SPEC.md — lesson template, quiz schema, lab layout, link rules
- [x] scripts/validate_content.py, scripts/check_links.py (+ tests)
- [x] pyproject.toml (uv, ruff, ty, pytest), tests/conftest.py load_lab()

## Workflow (parallel agents)
- [ ] 19 writer agents: 2 lessons + 2 quizzes each, verified videos/links
- [ ] 19 verifier agents: fact-check lessons, check every quiz answer, fix in place
- [ ] 5 lab agents: 16 labs (exercise + solution + README + tests)
- [ ] 5 lab reviewers: correctness of solutions/tests
- [ ] 1 app agent: app/server.py (stdlib, `claude -p` grading) + web/ SPA (lessons, quiz, review deck)
- [ ] completeness critic

## Integration (main thread)
- [ ] validate_content.py all OK; check_links.py 0 failed
- [ ] uv run pytest, ruff check, ty check green
- [ ] server smoke test incl. real Claude grading call
- [ ] README.md
- [ ] commit

## Publish (user asked 2026-12-18)
- [x] .gitignore covers .env, keys, credentials, local progress
- [x] LICENSE (MIT)
- [ ] secret scan of every tracked file and of git history (scaffold: clean; repeat before final push)
- [x] gh repo create shreyasvinaya/learn_llms --public, push main (scaffold pushed; push again when build is done)

## Review
(fill in at end)
