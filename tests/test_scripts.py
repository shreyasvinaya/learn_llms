import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import check_links  # noqa: E402
import validate_content as vc  # noqa: E402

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


def test_good_lesson_passes() -> None:
    body = " ".join(["word"] * 3000)
    md = "\n\n".join(
        [
            "# X01 · Title",
            "> why",
            "## Learning goals",
            "## Watch first",
            body,
            "## How frontier labs do it",
            "## Common mistakes and misconceptions",
            "## Read more",
            "## Key terms",
        ]
    )
    assert vc.check_lesson(LESSON, md) == []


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
    cur = json.loads((Path(__file__).resolve().parent.parent / "curriculum.json").read_text())
    ids = [lesson["id"] for lesson in cur["lessons"]]
    labs = {lab["id"] for lab in cur["labs"]}
    assert len(ids) == len(set(ids))
    for lesson in cur["lessons"]:
        assert set(lesson["labs"]) <= labs
        assert set(lesson["prereqs"]) <= set(ids)
