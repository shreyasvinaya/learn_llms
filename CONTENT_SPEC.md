# Content Spec

The contract for every lesson, quiz and lab in this repo. `scripts/validate_content.py` enforces the mechanical parts.

Reader: knows Python and has trained ML models. Goal: be able to build a 30-40B frontier-class LLM. Today is December 2026.

## Lessons (`content/<stream>/<ID>-<slug>.md`)

Plain Markdown, no front matter. Math with KaTeX: `$inline$` and `$$display$$` (no `\(` `\[`). Diagrams with fenced ```` ```mermaid ```` blocks. Code in fenced blocks with a language tag (`python`, `bash`, ...).

Required sections, as `##` headings, in this order (exact text):

1. `# <ID> · <Title>` (the only `#` heading)
2. One blockquote line under the title: why this lesson matters for building a 30-40B model.
3. `## Learning goals` — 4-8 bullets, each "You can ...".
4. `## Watch first` — 2-5 video resources. Each: `- [Title](url) — Author/channel, ~duration. What to watch for.` Only real, checked URLs (see "Links").
5. Body: several `##` sections that teach the scope from `curriculum.json`. Intuition first, then the precise math, then a small PyTorch/Python snippet where it helps, then a worked numeric example. Use `###` for subsections.
6. `## How frontier labs do it` — concrete 2024-2026 practice with named models/papers/years. Mark anything you could not verify as "reported" or leave it out.
7. `## Common mistakes and misconceptions` — 4-8 bullets, each "Wrong idea → Correct idea".
8. `## Lab` — only if the lesson has labs in `curriculum.json`: what the lab builds, the path, and the commands:
   `uv run pytest tests/labs/test_<lab_dir>.py` (solution) and `LAB_TARGET=exercise uv run pytest tests/labs/test_<lab_dir>.py` (your attempt).
9. `## Read more` — papers (prefer arXiv abs links), blog posts, docs. 4-12 items, one line each on why.
10. `## Key terms` — glossary: `- **Term** — one-line definition.`

Length: 3,000-7,000 words. Correct beats long. No filler, no hype. Explain every symbol the first time you use it. Write numbers with units.

## Quizzes (`quizzes/<ID>.json`)

```json
{
  "lesson": "M06",
  "questions": [ ... 12-18 questions ... ]
}
```

Every question has: `id` (`"<ID>-q01"`, unique, sequential), `type`, `difficulty` (1 easy, 2 medium, 3 hard), `prompt` (Markdown + KaTeX allowed), `explanation` (the full teaching answer shown after any attempt: why the right answer is right, with the key step), and `ref` (the exact text of the `##` or `###` heading in the lesson that teaches it, without the `#`s).

Types:

- `mcq` — one correct option. `options`: 4 objects `{"text", "correct": bool, "why"}`. `why` on a wrong option must name the specific misconception that leads a learner to pick it and correct it. `why` on the correct option confirms the reasoning.
- `multi` — select all that apply. Same `options` shape, 2+ correct, 4-6 options. Every option has `why`.
- `numeric` — `answer` (number), `tolerance` (relative, e.g. `0.02`), optional `unit` (string), and `common_errors`: list of `{"value": number, "why": "..."}` for predictable wrong results (e.g. forgot the factor 2 for K and V, used bits not bytes). The app matches a wrong answer against these (same tolerance) and shows the matching `why`.
- `order` — `items`: list of strings in the correct order (the app shuffles). `explanation` walks through the order.
- `free` — open answer graded by Claude. `reference_answer` (a model answer), `rubric` (3-6 strings, each one checkable point). Ask for explanation, comparison, design decisions or derivation sketches; not for trivia.

Mix per quiz: at least 6 `mcq`, 1 `multi`, 1 `order`, 2 `free`; at least 2 `numeric` when the lesson has any computable quantity. About 30% difficulty 1, 45% difficulty 2, 25% difficulty 3. Test understanding and application, not wording recall. Wrong options must be plausible. Do not make the correct option the longest one by habit.

## Labs (`labs/<lab_dir>/`)

- `exercise.py` — the learner's file: full docstrings, signatures and hints; bodies that need work raise `NotImplementedError("TODO: ...")`.
- `solution.py` — the reference: same public API, fully working, numpydoc docstrings, type annotations.
- `README.md` — goal, steps, what to read first (lesson IDs), how to run tests, stretch goals.
- Tests: `tests/labs/test_<lab_dir>.py` start with `from conftest import load_lab` and `impl = load_lab("<lab_dir>")`, which imports `solution` by default and `exercise` when `LAB_TARGET=exercise`.
- Dependencies: Python stdlib, `numpy`, `torch` only. CPU only. Each lab's tests finish in under 60 s.

## Links

Every URL must be real and resolve. Find them with web search, then check them: `uv run python scripts/check_links.py <files...>`. YouTube links are checked through oEmbed (a dead video fails). Never guess a URL or a video ID. If you cannot find a good video for a topic, use fewer videos, not invented ones.
