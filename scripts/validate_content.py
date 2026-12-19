"""Check lessons, quizzes and ``curriculum.json`` against CONTENT_SPEC.md.

Usage: ``uv run python scripts/validate_content.py [IDS...]`` (no IDs = all lessons and the
curriculum checks). Errors print as ``BAD`` and give exit code 1. Warnings print as ``WARN``
and keep exit code 0.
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
MIN_WORDS, WARN_WORDS, MAX_WORDS = 2500, 7000, 7500
CORE_MARKER = "- **Core:**"
LENGTH_CUE_MAX = 0.4  # max share of mcqs whose correct option is strictly longest (or shortest)
LENGTH_CUE_MIN_MCQ = 5  # the length-cue rule applies from this many mcqs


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


def prose_words(md: str) -> int:
    r"""
    Count words outside fenced code blocks.

    Parameters
    ----------
    md : str
        Markdown source.

    Returns
    -------
    int
        Number of whitespace-separated words, code fences removed.

    Examples
    --------
    >>> prose_words("one two\n```python\nx = 1\n```\nthree")
    3
    """
    return len(re.sub(r"```.*?```", "", md, flags=re.S).split())


def section_lines(md: str, title: str) -> list[str]:
    r"""
    Return the lines of one ``##`` section, without its heading.

    Lines inside code fences are kept; the section ends at the next ``#`` or ``##`` heading
    outside a fence.

    Parameters
    ----------
    md : str
        Markdown source.
    title : str
        Exact text of the ``##`` heading.

    Returns
    -------
    list of str
        The section's lines; empty when the section is missing.

    Examples
    --------
    >>> section_lines("## A\n- x\n## B\n- y", "A")
    ['- x']
    """
    out: list[str] = []
    inside, fenced = False, False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and re.match(r"^#{1,2}\s", line):
            inside = line.strip() == f"## {title}"
            continue
        if inside:
            out.append(line)
    return out


def core_markers(md: str) -> int:
    r"""
    Count ``- **Core:**`` bullets in the ``## Watch first`` section.

    Parameters
    ----------
    md : str
        Lesson Markdown.

    Returns
    -------
    int
        Number of bullets that mark the one video to watch if you watch only one.

    Examples
    --------
    >>> core_markers("## Watch first\n- **Core:** [A](u)\n- [B](v)\n## Next")
    1
    """
    return sum(line.startswith(CORE_MARKER) for line in section_lines(md, "Watch first"))


def lesson_warnings(md: str) -> list[str]:
    r"""
    Return soft spec issues for one lesson: they print but do not fail the run.

    Parameters
    ----------
    md : str
        The lesson Markdown.

    Returns
    -------
    list of str
        Warning messages; empty when there is nothing to flag.

    Examples
    --------
    >>> lesson_warnings("## Watch first\n- **Core:** [A](u)\n" + "w " * 3000)
    []
    >>> lesson_warnings("## Watch first\n- [A](u)\n" + "w " * 7100)[0]
    'long: 7105 prose words (spec: 3000-7000; fails above 7500)'
    """
    warns = []
    words = prose_words(md)
    if WARN_WORDS < words <= MAX_WORDS:
        warns.append(
            f"long: {words} prose words (spec: 3000-{WARN_WORDS}; fails above {MAX_WORDS})"
        )
    if core_markers(md) == 0:
        warns.append(f"no '{CORE_MARKER}' bullet in '## Watch first'")
    return warns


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
    words = prose_words(md)
    if words < MIN_WORDS:
        errs.append(f"too short: {words} words (spec: 3000-{WARN_WORDS})")
    if words > MAX_WORDS:
        errs.append(
            f"too long: {words} prose words (spec: 3000-{WARN_WORDS}, hard limit {MAX_WORDS})"
        )
    if (n := core_markers(md)) > 1:
        errs.append(f"'## Watch first' has {n} '{CORE_MARKER}' bullets; mark at most one")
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


def length_cues(questions: list[dict]) -> tuple[int, int, int]:
    """
    Count ``mcq`` questions whose correct option stands out by its length.

    A learner who always picks the longest (or shortest) option should not beat the quiz.
    Length is the number of characters in the option ``text``. Ties do not count.

    Parameters
    ----------
    questions : list of dict
        Quiz questions; only ``mcq`` ones with exactly one correct option are counted.

    Returns
    -------
    tuple of (int, int, int)
        ``(longest, shortest, n_mcq)``: how many correct options are strictly the longest,
        how many are strictly the shortest, and how many mcqs were counted.

    Examples
    --------
    >>> def q(*texts):
    ...     return {"type": "mcq", "options": [
    ...         {"text": t, "correct": i == 0} for i, t in enumerate(texts)]}
    >>> length_cues([q("long one", "a", "b", "c"), q("x", "yy", "zz", "ww"), q("a", "b", "c", "d")])
    (1, 1, 3)
    """
    longest = shortest = n = 0
    for q in questions:
        opts = q.get("options") or []
        if q.get("type") != "mcq" or sum(o.get("correct") is True for o in opts) != 1:
            continue
        n += 1
        right = next(len(str(o.get("text", ""))) for o in opts if o.get("correct") is True)
        others = [len(str(o.get("text", ""))) for o in opts if o.get("correct") is not True]
        if others and right > max(others):
            longest += 1
        if others and right < min(others):
            shortest += 1
    return longest, shortest, n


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
    longest, shortest, n_mcq = length_cues(qs)
    if n_mcq >= LENGTH_CUE_MIN_MCQ:
        for k, word in ((longest, "longest"), (shortest, "shortest")):
            if k > LENGTH_CUE_MAX * n_mcq:
                errs.append(
                    f"length cue: the correct option is strictly the {word} in {k} of {n_mcq} "
                    f"mcq ({round(100 * k / n_mcq)}%; limit {round(100 * LENGTH_CUE_MAX)}%, "
                    "aim for under 30%)"
                )
    return errs


def find_cycle(graph: dict[str, list[str]]) -> list[str] | None:
    """
    Return one cycle in a directed graph, or None if there is none.

    Parameters
    ----------
    graph : dict of str to list of str
        Node -> the nodes it points to (here: lesson -> its prereqs). Unknown targets are
        ignored.

    Returns
    -------
    list of str or None
        The nodes of a cycle, with the first node repeated at the end; None for a DAG.

    Examples
    --------
    >>> find_cycle({"a": ["b"], "b": []}) is None
    True
    >>> find_cycle({"a": ["b"], "b": ["c"], "c": ["a"]})
    ['a', 'b', 'c', 'a']
    """
    state: dict[str, int] = {}  # 1 = on the current path, 2 = done
    path: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 1
        path.append(node)
        for nxt in graph.get(node, []):
            if nxt not in graph:
                continue
            if state.get(nxt) == 1:
                return path[path.index(nxt) :] + [nxt]
            if nxt not in state and (cycle := visit(nxt)):
                return cycle
        state[node] = 2
        path.pop()
        return None

    for node in graph:
        if node not in state and (cycle := visit(node)):
            return cycle
    return None


def check_curriculum(cur: dict, root: Path | None = None) -> list[str]:
    """
    Return consistency errors in ``curriculum.json``.

    Checks unique lesson IDs; every lesson has an integer ``phase`` listed in the top-level
    ``phases``; prereqs exist and sit in the same or an earlier phase; the prereq graph has
    no cycle; ``lesson.labs`` and ``lab.lessons`` agree both ways; and, when ``root`` is
    given, every lab ``path`` exists.

    Parameters
    ----------
    cur : dict
        Parsed ``curriculum.json``.
    root : Path or None
        Repo root for the lab path check; None skips it.

    Returns
    -------
    list of str
        Error messages; empty when the curriculum is consistent.

    Examples
    --------
    >>> cur = {"phases": [{"id": 1}, {"id": 2}], "labs": [], "lessons": [
    ...     {"id": "A", "phase": 2, "prereqs": [], "labs": []},
    ...     {"id": "B", "phase": 1, "prereqs": ["A"], "labs": []}]}
    >>> check_curriculum(cur)
    ['B (phase 1) has prereq A from a later phase (2)']
    """
    errs: list[str] = []
    lessons = cur.get("lessons") or []
    labs = cur.get("labs") or []
    ids = [lesson["id"] for lesson in lessons]
    if len(ids) != len(set(ids)):
        errs.append(f"duplicate lesson ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    phase_ids = [p.get("id") for p in cur.get("phases") or []]
    if len(phase_ids) != len(set(phase_ids)):
        errs.append(f"duplicate phase ids: {phase_ids}")
    phase = {lesson["id"]: lesson.get("phase") for lesson in lessons}
    for lesson in lessons:
        lid, ph = lesson["id"], lesson.get("phase")
        if type(ph) is not int or ph not in phase_ids:
            errs.append(f"{lid}: phase {ph!r} is not an integer id from 'phases' {phase_ids}")
            continue
        for pre in lesson.get("prereqs") or []:
            if pre not in phase:
                errs.append(f"{lid}: unknown prereq {pre}")
            elif type(phase[pre]) is int and phase[pre] > ph:
                errs.append(
                    f"{lid} (phase {ph}) has prereq {pre} from a later phase ({phase[pre]})"
                )
    cycle = find_cycle({lesson["id"]: list(lesson.get("prereqs") or []) for lesson in lessons})
    if cycle:
        errs.append(f"prereq cycle: {' -> '.join(cycle)}")
    lab_lessons = {lab["id"]: set(lab.get("lessons") or []) for lab in labs}
    for lesson in lessons:
        for x in lesson.get("labs") or []:
            if x not in lab_lessons:
                errs.append(f"{lesson['id']}: unknown lab {x}")
            elif lesson["id"] not in lab_lessons[x]:
                errs.append(f"{lesson['id']} lists lab {x}, but {x}.lessons does not list it")
    lesson_labs = {lesson["id"]: set(lesson.get("labs") or []) for lesson in lessons}
    for lab in labs:
        for lid in lab.get("lessons") or []:
            if lid not in lesson_labs:
                errs.append(f"{lab['id']}: unknown lesson {lid}")
            elif lab["id"] not in lesson_labs[lid]:
                errs.append(f"{lab['id']} lists lesson {lid}, but {lid}.labs does not list it")
        if root is not None and not (root / lab["path"]).is_dir():
            errs.append(f"{lab['id']}: path {lab['path']} does not exist")
    return errs


def main(ids: list[str]) -> int:
    """
    Validate the selected lessons and print a report.

    Each lesson prints as ``OK``, ``WARN`` (soft issues only) or ``BAD`` (spec errors).
    With no IDs, the curriculum checks run too.

    Parameters
    ----------
    ids : list of str
        Lesson IDs to check; empty means all lessons plus the curriculum checks.

    Returns
    -------
    int
        Process exit code: 0 when there are no errors (warnings allowed), 1 otherwise.
    """
    cur = json.loads((ROOT / "curriculum.json").read_text())
    bad = warned = 0
    if not ids:
        cerrs = check_curriculum(cur, ROOT)
        print(f"{'OK ' if not cerrs else 'BAD'} curriculum.json")
        for e in cerrs:
            print(f"    - {e}")
        bad += bool(cerrs)
    for lesson in cur["lessons"]:
        if ids and lesson["id"] not in ids:
            continue
        errs: list[str] = []
        warns: list[str] = []
        md_path, quiz_path = ROOT / lesson["file"], ROOT / lesson["quiz"]
        md = md_path.read_text() if md_path.exists() else None
        if md is None:
            errs.append(f"missing {lesson['file']}")
        else:
            errs += check_lesson(lesson, md)
            warns += lesson_warnings(md)
        if not quiz_path.exists():
            errs.append(f"missing {lesson['quiz']}")
        else:
            try:
                errs += check_quiz(lesson, json.loads(quiz_path.read_text()), md)
            except json.JSONDecodeError as exc:
                errs.append(f"quiz is not valid JSON: {exc}")
        print(f"{'BAD ' if errs else 'WARN' if warns else 'OK  '} {lesson['id']}")
        for e in errs:
            print(f"    - {e}")
        for w in warns:
            print(f"    - WARN {w}")
        bad += bool(errs)
        warned += bool(warns) and not errs
    print(f"{bad} bad, {warned} with warnings only")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
