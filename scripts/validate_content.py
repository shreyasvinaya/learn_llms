"""Check lessons and quizzes against CONTENT_SPEC.md.

Usage: ``uv run python scripts/validate_content.py [IDS...]`` (no IDs = all lessons).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = [
    "Learning goals",
    "Watch first",
    "How frontier labs do it",
    "Common mistakes and misconceptions",
    "Read more",
    "Key terms",
]
TYPES = {"mcq", "multi", "numeric", "order", "free"}


def headings(md: str) -> list[tuple[int, str]]:
    r"""
    Return ``(level, text)`` for every Markdown heading outside code fences.

    Parameters
    ----------
    md : str
        Markdown source.

    Returns
    -------
    list of tuple of (int, str)
        Heading level and text, in document order.

    Examples
    --------
    >>> headings("# A\n```\n# not\n```\n## B")
    [(1, 'A'), (2, 'B')]
    """
    out, fenced = [], False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        m = re.match(r"^(#{1,6})\s+(.*?)\s*$", line)
        if m and not fenced:
            out.append((len(m.group(1)), m.group(2)))
    return out


def check_lesson(lesson: dict, md: str) -> list[str]:
    """
    Return spec violations for one lesson's Markdown.

    Parameters
    ----------
    lesson : dict
        The lesson entry from ``curriculum.json``.
    md : str
        The lesson Markdown.

    Returns
    -------
    list of str
        Error messages; empty when the lesson passes.
    """
    errs = []
    hs = headings(md)
    h1 = [t for lvl, t in hs if lvl == 1]
    if len(h1) != 1 or not h1[0].startswith(f"{lesson['id']} · "):
        errs.append(f"needs exactly one '# {lesson['id']} · <Title>' heading, got {h1}")
    h2 = [t for lvl, t in hs if lvl == 2]
    want = REQUIRED[:4] + (["Lab"] if lesson["labs"] else []) + REQUIRED[4:]
    pos = [h2.index(w) if w in h2 else -1 for w in want]
    for w, p in zip(want, pos, strict=True):
        if p < 0:
            errs.append(f"missing '## {w}'")
    found = [p for p in pos if p >= 0]
    if found != sorted(found):
        errs.append(f"required sections out of order: {want}")
    if not lesson["labs"] and "Lab" in h2:
        errs.append("has '## Lab' but curriculum lists no labs")
    if h2 and h2[0] != "Learning goals":
        errs.append("first ## section must be 'Learning goals'")
    words = len(re.sub(r"```.*?```", "", md, flags=re.S).split())
    if words < 2500:
        errs.append(f"too short: {words} words (spec: 3000-7000)")
    if "\\(" in md or "\\[" in md:
        errs.append("use $...$ / $$...$$ for math, not \\( or \\[")
    return errs


def check_options(q: dict, multi: bool) -> list[str]:
    """
    Return errors for an ``mcq`` or ``multi`` question's options.

    Parameters
    ----------
    q : dict
        The question.
    multi : bool
        True for ``multi`` (2+ correct), False for ``mcq`` (exactly 1 correct).

    Returns
    -------
    list of str
        Error messages.
    """
    opts = q.get("options") or []
    errs = []
    if multi and not 4 <= len(opts) <= 6:
        errs.append("multi needs 4-6 options")
    if not multi and len(opts) != 4:
        errs.append("mcq needs exactly 4 options")
    for o in opts:
        if not o.get("text") or not o.get("why") or not isinstance(o.get("correct"), bool):
            errs.append(f"option needs text, why, correct(bool): {str(o)[:60]}")
    n = sum(bool(o.get("correct")) for o in opts)
    if multi and n < 2:
        errs.append("multi needs 2+ correct options")
    if not multi and n != 1:
        errs.append(f"mcq needs exactly 1 correct option, has {n}")
    return errs


def check_quiz(lesson: dict, quiz: dict, md: str | None) -> list[str]:
    """
    Return spec violations for one quiz.

    Parameters
    ----------
    lesson : dict
        The lesson entry from ``curriculum.json``.
    quiz : dict
        Parsed quiz JSON.
    md : str or None
        Lesson Markdown, used to check ``ref`` headings; None skips that check.

    Returns
    -------
    list of str
        Error messages; empty when the quiz passes.

    Examples
    --------
    >>> check_quiz({"id": "X"}, {"lesson": "Y", "questions": []}, None)[0]
    "lesson field is 'Y', expected 'X'"
    """
    lid = lesson["id"]
    errs = []
    if quiz.get("lesson") != lid:
        errs.append(f"lesson field is {quiz.get('lesson')!r}, expected {lid!r}")
    qs = quiz.get("questions") or []
    if not 12 <= len(qs) <= 18:
        errs.append(f"needs 12-18 questions, has {len(qs)}")
    refs = {t for _, t in headings(md)} if md else None
    counts: dict[str, int] = {}
    for i, q in enumerate(qs, 1):
        qid = q.get("id", f"#{i}")
        e = []
        if q.get("id") != f"{lid}-q{i:02d}":
            e.append(f"id should be {lid}-q{i:02d}")
        t = q.get("type")
        counts[t] = counts.get(t, 0) + 1
        if t not in TYPES:
            e.append(f"bad type {t!r}")
        if q.get("difficulty") not in (1, 2, 3):
            e.append("difficulty must be 1, 2 or 3")
        for k in ("prompt", "explanation", "ref"):
            if not q.get(k):
                e.append(f"missing {k}")
        if refs is not None and q.get("ref") and q["ref"] not in refs:
            e.append(f"ref {q['ref']!r} is not a heading in the lesson")
        if t in ("mcq", "multi"):
            e += check_options(q, t == "multi")
        if t == "numeric":
            if not isinstance(q.get("answer"), (int, float)):
                e.append("numeric needs a number 'answer'")
            if not isinstance(q.get("tolerance"), (int, float)) or q["tolerance"] < 0:
                e.append("numeric needs tolerance >= 0")
            for ce in q.get("common_errors") or []:
                if not isinstance(ce.get("value"), (int, float)) or not ce.get("why"):
                    e.append("common_errors items need number value and why")
        if t == "order" and len(q.get("items") or []) < 3:
            e.append("order needs 3+ items")
        if t == "free":
            if not q.get("reference_answer"):
                e.append("free needs reference_answer")
            if not 3 <= len(q.get("rubric") or []) <= 6:
                e.append("free needs 3-6 rubric points")
        errs += [f"{qid}: {m}" for m in e]
    need = {"mcq": 6, "multi": 1, "order": 1, "free": 2}
    for t, n in need.items():
        if counts.get(t, 0) < n:
            errs.append(f"needs at least {n} {t}, has {counts.get(t, 0)}")
    return errs


def main(ids: list[str]) -> int:
    """
    Validate the selected lessons and print a report.

    Parameters
    ----------
    ids : list of str
        Lesson IDs to check; empty means all.

    Returns
    -------
    int
        Process exit code: 0 when everything passes, 1 otherwise.
    """
    cur = json.loads((ROOT / "curriculum.json").read_text())
    lab_ids = {lab["id"] for lab in cur["labs"]}
    bad = 0
    for lesson in cur["lessons"]:
        if ids and lesson["id"] not in ids:
            continue
        errs = [f"unknown lab {x}" for x in lesson["labs"] if x not in lab_ids]
        md_path, quiz_path = ROOT / lesson["file"], ROOT / lesson["quiz"]
        md = md_path.read_text() if md_path.exists() else None
        if md is None:
            errs.append(f"missing {lesson['file']}")
        else:
            errs += check_lesson(lesson, md)
        if not quiz_path.exists():
            errs.append(f"missing {lesson['quiz']}")
        else:
            try:
                errs += check_quiz(lesson, json.loads(quiz_path.read_text()), md)
            except json.JSONDecodeError as exc:
                errs.append(f"quiz is not valid JSON: {exc}")
        print(f"{'OK ' if not errs else 'BAD'} {lesson['id']}")
        for e in errs:
            print(f"    - {e}")
        bad += bool(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
