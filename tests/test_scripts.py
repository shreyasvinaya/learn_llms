import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import check_links  # noqa: E402
import validate_content as vc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LESSON = {"id": "X01", "labs": []}


def mcq(i: int, correct: int = 1) -> dict:
    return {
        "id": f"X01-q{i:02d}",
        "type": "mcq",
        "difficulty": 1,
        "prompt": "p",
        "explanation": "e",
        "ref": "Learning goals",
        "options": [{"text": str(k), "correct": k < correct, "why": "w"} for k in range(4)],
    }


def lesson_md(words: int = 3000, watch: str = "- **Core:** [A](https://a.example) — x") -> str:
    return "\n\n".join(
        [
            "# X01 · Title",
            "> why",
            "## Learning goals",
            "## Watch first",
            watch,
            " ".join(["word"] * words),
            "## How frontier labs do it",
            "## Common mistakes and misconceptions",
            "## Read more",
            "## Key terms",
        ]
    )


def mcq_texts(i: int, texts: list[str]) -> dict:
    """An mcq whose first option is the correct one."""
    q = mcq(i)
    q["options"] = [{"text": t, "correct": k == 0, "why": "w"} for k, t in enumerate(texts)]
    return q


def test_good_lesson_passes() -> None:
    md = lesson_md()
    assert vc.check_lesson(LESSON, md) == []
    assert vc.lesson_warnings(md) == []


def test_word_limits_warn_then_fail() -> None:
    base = vc.prose_words(lesson_md(0))
    at_warn = lesson_md(7000 - base)
    assert vc.prose_words(at_warn) == 7000
    assert vc.check_lesson(LESSON, at_warn) == [] and vc.lesson_warnings(at_warn) == []
    over_warn = lesson_md(7001 - base)
    assert vc.check_lesson(LESSON, over_warn) == []
    assert any("7001 prose words" in w for w in vc.lesson_warnings(over_warn))
    at_fail = lesson_md(7500 - base)
    assert vc.check_lesson(LESSON, at_fail) == [] and vc.lesson_warnings(at_fail)
    over_fail = lesson_md(7501 - base)
    assert any("too long: 7501" in e for e in vc.check_lesson(LESSON, over_fail))
    assert not any("long" in w for w in vc.lesson_warnings(over_fail))
    assert any("too short" in e for e in vc.check_lesson(LESSON, lesson_md(100)))


def test_code_fences_do_not_count_as_words() -> None:
    md = lesson_md(7000 - vc.prose_words(lesson_md(0))) + "\n```python\n" + "x " * 900 + "\n```\n"
    assert vc.prose_words(md) == 7000
    assert vc.lesson_warnings(md) == []


def test_core_marker() -> None:
    none = lesson_md(watch="- [A](https://a.example) — x")
    assert vc.check_lesson(LESSON, none) == []
    assert any("Core" in w for w in vc.lesson_warnings(none))
    two = lesson_md(watch="- **Core:** [A](u) — x\n- **Core:** [B](v) — y")
    assert any("2 '- **Core:**' bullets" in e for e in vc.check_lesson(LESSON, two))
    elsewhere = lesson_md(watch="- [A](u)").replace("## Key terms", "## Key terms\n\n- **Core:** x")
    assert vc.core_markers(elsewhere) == 0


def test_main_warnings_do_not_fail(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    (tmp_path / "quizzes").mkdir()
    lesson = {"id": "X01", "file": "X01.md", "quiz": "quizzes/X01.json", "labs": []}
    (tmp_path / "curriculum.json").write_text(json.dumps({"lessons": [lesson], "labs": []}))
    (tmp_path / "X01.md").write_text(lesson_md(7100 - vc.prose_words(lesson_md(0))))
    qs = [mcq(i) for i in range(1, 9)]
    qs += [mcq(9) | {"type": "multi", "options": [{"text": "a", "correct": True, "why": "w"}] * 4}]
    qs += [mcq(10) | {"type": "order", "items": ["a", "b", "c"]}]
    free = {"type": "free", "reference_answer": "r", "rubric": ["a", "b", "c"]}
    qs += [mcq(11) | free, mcq(12) | free]
    (tmp_path / "quizzes" / "X01.json").write_text(json.dumps({"lesson": "X01", "questions": qs}))
    monkeypatch.setattr(vc, "ROOT", tmp_path)
    assert vc.main(["X01"]) == 0
    out = capsys.readouterr().out
    assert "WARN X01" in out and "7100 prose words" in out
    (tmp_path / "X01.md").write_text(lesson_md(7600))
    assert vc.main(["X01"]) == 1
    assert "BAD  X01" in capsys.readouterr().out


def test_lesson_missing_section_and_bad_math() -> None:
    errs = vc.check_lesson(LESSON, "# X01 · T\n## Learning goals\n\\(x\\)")
    assert any("Key terms" in e for e in errs)
    assert any("math" in e for e in errs)


def test_quiz_rules() -> None:
    qs = [mcq(i) for i in range(1, 13)]
    errs = vc.check_quiz(LESSON, {"lesson": "X01", "questions": qs}, "## Learning goals")
    assert "needs at least 1 multi, has 0" in errs
    qs[0] = mcq(1, correct=2)
    errs = vc.check_quiz(LESSON, {"lesson": "X01", "questions": qs}, "## Learning goals")
    assert any("exactly 1 correct" in e for e in errs)


def test_length_cue() -> None:
    long_right = ["the long correct answer", "short a", "short b", "short c"]
    plain = ["aaaa", "bbbb", "cccc", "dddd"]
    short_right = ["no", "longer wrong 1", "longer wrong 2", "longer wrong 3"]
    qs = [mcq_texts(i, long_right) for i in range(1, 4)]  # 3 of 7 = 43% longest
    qs += [mcq_texts(i, plain) for i in range(4, 8)]
    assert vc.length_cues(qs) == (3, 0, 7)
    errs = vc.check_quiz(LESSON, {"lesson": "X01", "questions": qs}, None)
    assert any("strictly the longest in 3 of 7 mcq" in e for e in errs)
    qs[2] = mcq_texts(3, plain)  # 2 of 7 = 29%: passes
    errs = vc.check_quiz(LESSON, {"lesson": "X01", "questions": qs}, None)
    assert not any("length cue" in e for e in errs)
    qs = [mcq_texts(i, short_right) for i in range(1, 4)] + [mcq_texts(4, plain)] * 4
    errs = vc.check_quiz(LESSON, {"lesson": "X01", "questions": qs}, None)
    assert any("strictly the shortest in 3 of 7 mcq" in e for e in errs)


def test_length_cue_limit_is_strictly_more_than_40_percent() -> None:
    long_right = ["the long correct answer", "short a", "short b", "short c"]
    plain = ["aaaa", "bbbb", "cccc", "dddd"]
    qs = [mcq_texts(1, long_right), mcq_texts(2, long_right)] + [mcq_texts(3, plain)] * 3
    errs = vc.check_quiz(LESSON, {"lesson": "X01", "questions": qs}, None)
    assert not any("length cue" in e for e in errs)  # 2 of 5 = 40%: passes
    qs[2] = mcq_texts(3, long_right)
    errs = vc.check_quiz(LESSON, {"lesson": "X01", "questions": qs}, None)
    assert any("longest in 3 of 5 mcq" in e for e in errs)


def test_length_cue_needs_five_mcq_and_ignores_ties() -> None:
    long_right = ["the long correct answer", "short a", "short b", "short c"]
    qs = [mcq_texts(i, long_right) for i in range(1, 5)]
    errs = vc.check_quiz(LESSON, {"lesson": "X01", "questions": qs}, None)
    assert not any("length cue" in e for e in errs)
    tie = ["same len", "same len", "short", "short"]
    assert vc.length_cues([mcq_texts(1, tie)]) == (0, 0, 1)


def test_quiz_ref_must_be_heading() -> None:
    q = mcq(1) | {"ref": "Nope"}
    errs = vc.check_quiz(LESSON, {"lesson": "X01", "questions": [q]}, "## Learning goals")
    assert any("not a heading" in e for e in errs)


def test_extract_urls_and_youtube() -> None:
    urls = check_links.extract_urls("[a](https://youtu.be/abc), https://arxiv.org/abs/1706.03762.")
    assert urls == ["https://youtu.be/abc", "https://arxiv.org/abs/1706.03762"]
    assert check_links.is_youtube(urls[0]) and not check_links.is_youtube(urls[1])


def test_parse_watch_page() -> None:
    ok = '<title>Lecture 9 - YouTube</title> "playabilityStatus":{"status":"OK","x":1}'
    assert check_links.parse_watch_page(ok) == ("OK", "Lecture 9")
    gone = '<title>YouTube</title> "playabilityStatus":{"status":"ERROR","reason":"x"}'
    assert check_links.parse_watch_page(gone) == ("ERROR", "YouTube")
    assert check_links.parse_watch_page("<html></html>") == ("", "")


def test_curriculum_is_consistent() -> None:
    cur = json.loads((ROOT / "curriculum.json").read_text())
    ids = [lesson["id"] for lesson in cur["lessons"]]
    labs = {lab["id"] for lab in cur["labs"]}
    assert len(ids) == len(set(ids))
    for lesson in cur["lessons"]:
        assert set(lesson["labs"]) <= labs
        assert set(lesson["prereqs"]) <= set(ids)
    # Phases, prereq order and cycles, and lab <-> lesson links in both directions.
    assert vc.check_curriculum(cur) == []


def test_lab_paths_exist() -> None:
    cur = json.loads((ROOT / "curriculum.json").read_text())
    assert [e for e in vc.check_curriculum(cur, ROOT) if "does not exist" in e] == []


def small_curriculum() -> dict:
    return {
        "phases": [{"id": 1}, {"id": 2}],
        "labs": [{"id": "L1", "path": "labs/l1", "lessons": ["B"]}],
        "lessons": [
            {"id": "A", "phase": 1, "prereqs": [], "labs": []},
            {"id": "B", "phase": 2, "prereqs": ["A"], "labs": ["L1"]},
        ],
    }


def test_check_curriculum_rules(tmp_path: Path) -> None:
    good = small_curriculum()
    assert vc.check_curriculum(good) == []
    assert vc.check_curriculum(good, tmp_path) == ["L1: path labs/l1 does not exist"]
    (tmp_path / "labs" / "l1").mkdir(parents=True)
    assert vc.check_curriculum(good, tmp_path) == []

    cur = copy.deepcopy(good)
    cur["lessons"][0]["phase"] = 3
    assert any("phase 3 is not an integer id" in e for e in vc.check_curriculum(cur))
    cur["lessons"][0]["phase"] = "1"
    assert any("is not an integer id" in e for e in vc.check_curriculum(cur))

    cur = copy.deepcopy(good)
    cur["lessons"][0]["phase"], cur["lessons"][1]["phase"] = 2, 1
    assert vc.check_curriculum(cur) == ["B (phase 1) has prereq A from a later phase (2)"]

    cur = copy.deepcopy(good)
    cur["lessons"][0]["prereqs"] = ["B"]
    assert any("prereq cycle: A -> B -> A" in e for e in vc.check_curriculum(cur))

    cur = copy.deepcopy(good)
    cur["lessons"][1]["labs"] = []
    assert vc.check_curriculum(cur) == ["L1 lists lesson B, but B.labs does not list it"]
    cur = copy.deepcopy(good)
    cur["lessons"][0]["labs"] = ["L1"]
    assert vc.check_curriculum(cur) == ["A lists lab L1, but L1.lessons does not list it"]
    cur["lessons"][0]["labs"] = ["L9"]
    assert vc.check_curriculum(cur) == ["A: unknown lab L9"]

    cur = copy.deepcopy(good)
    cur["lessons"][1]["prereqs"] = ["Z"]
    assert vc.check_curriculum(cur) == ["B: unknown prereq Z"]
    cur = copy.deepcopy(good)
    cur["lessons"].append(copy.deepcopy(cur["lessons"][0]))
    assert any("duplicate lesson ids: ['A']" in e for e in vc.check_curriculum(cur))
    cur = copy.deepcopy(good)
    del cur["lessons"][0]["phase"]
    assert any("A: phase None" in e for e in vc.check_curriculum(cur))
