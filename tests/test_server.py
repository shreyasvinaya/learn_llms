import json
import subprocess
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NoReturn

import pytest

from app import server

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def base_url() -> Iterator[str]:
    srv = server.make_server(FIXTURES, "127.0.0.1", 0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url: str) -> tuple[int, str, bytes]:
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.headers["Content-Type"], r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers["Content-Type"], e.read()


def post(url: str, body: Any, ctype: str = "application/json") -> tuple[int, dict]:
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class FakeRun:
    """Stands in for subprocess.run and records the command."""

    def __init__(self, stdout: str = "", returncode: int = 0, exc: Exception | None = None) -> None:
        self.stdout, self.returncode, self.exc = stdout, returncode, exc
        self.calls: list[dict] = []

    def __call__(self, cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append({"cmd": cmd, **kwargs})
        if self.exc:
            raise self.exc
        return subprocess.CompletedProcess(cmd, self.returncode, self.stdout, "boom")


GRADE = {
    "score": 67,
    "verdict": "partial",
    "rubric": [{"point": "variance", "met": True, "comment": "ok"}],
    "what_you_got_right": "variance",
    "what_is_wrong_or_missing": "saturation",
    "corrected_answer": "...",
    "next_step": "Re-read 'Why scale by $\\sqrt{d_k}$'",
}


@pytest.fixture
def claude_ok(monkeypatch: pytest.MonkeyPatch) -> Callable[[dict], FakeRun]:
    monkeypatch.setattr(server.shutil, "which", lambda name: "/usr/bin/claude")

    def install(payload: dict) -> FakeRun:
        fake = FakeRun(json.dumps(payload))
        monkeypatch.setattr(server.subprocess, "run", fake)
        return fake

    return install


# --- static serving -------------------------------------------------------------------


def test_root_serves_index(base_url: str) -> None:
    status, ctype, body = get(base_url + "/")
    assert status == 200 and ctype.startswith("text/html") and b"fixture" in body


def test_static_types(base_url: str) -> None:
    status, ctype, body = get(base_url + "/content/core/T01-attention.md")
    assert status == 200 and ctype == "text/markdown; charset=utf-8"
    assert get(base_url + "/curriculum.json")[1].startswith("application/json")
    assert get(base_url + "/quizzes/T01.json")[0] == 200
    assert get(base_url + "/labs/l99_demo/README.md")[0] == 200


@pytest.mark.parametrize(
    "path",
    [
        "/secret.txt",
        "/../secret.txt",
        "/web/../secret.txt",
        "/web/%2e%2e/secret.txt",
        "/content/..%2fsecret.txt",
        "/web/",
        "/web/.hidden",
        "/tests/test_server.py",
        "/web/missing.js",
    ],
)
def test_blocked_paths(base_url: str, path: str) -> None:
    assert get(base_url + path)[0] == 404


def test_resolve_static_blocks_traversal() -> None:
    assert server.resolve_static(FIXTURES, "/../secret.txt") is None
    assert server.resolve_static(FIXTURES, "/content/../secret.txt") is None
    assert server.resolve_static(FIXTURES, "/web/index.html") is not None


# --- section extraction and prompts ---------------------------------------------------


def test_extract_section_stops_at_same_level_and_skips_code() -> None:
    md = (FIXTURES / "content/core/T01-attention.md").read_text()
    sec = server.extract_section(md, "Scaled dot-product attention")
    assert sec.startswith("## Scaled dot-product attention")
    assert "### Why scale" in sec and "# ## not a heading" in sec
    assert "Common mistakes" not in sec
    sub = server.extract_section(md, "why scale by $\\sqrt{d_k}$")
    assert sub.startswith("### Why scale") and sub.endswith("```")


def test_lesson_markdown_and_missing_lesson() -> None:
    assert server.lesson_markdown(FIXTURES, "T01").startswith("# T01")
    assert server.lesson_markdown(FIXTURES, "Z99") == ""


def test_grade_prompt_contains_rubric_reference_section_answer() -> None:
    q = server.load_question(FIXTURES, "T01", "T01-q03")
    section = server.ref_section(FIXTURES, "T01", q)
    prompt = server.build_grade_prompt("T01", q, "MY ANSWER", section)
    for point in q["rubric"]:
        assert point in prompt
    assert q["reference_answer"] in prompt
    assert "Dot products of random vectors" in prompt
    assert "<student_answer>\nMY ANSWER\n</student_answer>" in prompt


def test_ask_prompt_includes_options_and_history() -> None:
    q = server.load_question(FIXTURES, "T01", "T01-q01")
    prompt = server.build_ask_prompt(
        "T01", q, "$d_k$", "still lost", [{"role": "assistant", "content": "earlier"}], "SEC"
    )
    assert "[CORRECT] $\\sqrt{d_k}$" in prompt and "over-shrinks" in prompt
    assert "Tutor: earlier" in prompt and "still lost" in prompt and "SEC" in prompt


def test_load_question_errors() -> None:
    with pytest.raises(server.BadRequestError):
        server.load_question(FIXTURES, "../x", "q")
    with pytest.raises(server.BadRequestError):
        server.load_question(FIXTURES, "T01", "T01-q99")
    with pytest.raises(server.BadRequestError):
        server.load_question(FIXTURES, "Z99", "Z99-q01")


# --- API ------------------------------------------------------------------------------


def test_grade_happy_path(
    base_url: str, claude_ok: Callable[[dict], FakeRun], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_GUIDE_MODEL", "haiku")
    fake = claude_ok(
        {"type": "result", "is_error": False, "result": "", "structured_output": GRADE}
    )
    status, body = post(
        base_url + "/api/grade",
        {"lesson": "T01", "question_id": "T01-q03", "answer": "variance grows"},
    )
    assert status == 200 and body == GRADE
    call = fake.calls[0]
    cmd = call["cmd"]
    assert cmd[cmd.index("--model") + 1] == "haiku"
    assert cmd[cmd.index("--tools") + 1] == "" and "--strict-mcp-config" in cmd
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == server.GRADE_SCHEMA
    assert "--system-prompt" in cmd and "--no-session-persistence" in cmd
    assert call["stdin"] == subprocess.DEVNULL and call["timeout"] == 180
    assert Path(call["cwd"]) != Path.cwd() and not Path(call["cwd"]).exists()
    assert (
        "variance grows" in cmd[2]
        and cmd[cmd.index("--system-prompt") + 1] == server.TUTOR_SYSTEM_PROMPT
    )


def test_grade_rejects_non_free_and_bad_input(
    base_url: str, claude_ok: Callable[[dict], FakeRun]
) -> None:
    claude_ok({"is_error": False, "structured_output": GRADE})
    url = base_url + "/api/grade"
    assert post(url, {"lesson": "T01", "question_id": "T01-q01", "answer": "x"})[0] == 400
    assert post(url, {"lesson": "T01", "question_id": "T01-q03", "answer": ""})[0] == 400
    assert (
        post(url, {"lesson": "T01", "question_id": "T01-q03", "answer": "x"}, "text/plain")[0]
        == 400
    )
    assert post(url, ["not", "an", "object"])[0] == 400
    assert post(base_url + "/api/nope", {})[0] == 404


def test_ask_happy_path(base_url: str, claude_ok: Callable[[dict], FakeRun]) -> None:
    fake = claude_ok({"type": "result", "is_error": False, "result": "Think of **variance**."})
    status, body = post(
        base_url + "/api/ask",
        {
            "lesson": "T01",
            "question_id": "T01-q02",
            "user_answer": "0.015625",
            "message": "I still do not get it",
            "history": [{"role": "user", "content": "why?"}],
        },
    )
    assert status == 200 and body == {"reply": "Think of **variance**."}
    cmd = fake.calls[0]["cmd"]
    assert "--json-schema" not in cmd
    assert "You divided by $d_k$" in cmd[2] and "I still do not get it" in cmd[2]


def test_cli_missing_gives_503(base_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    status, body = post(
        base_url + "/api/grade", {"lesson": "T01", "question_id": "T01-q03", "answer": "x"}
    )
    assert status == 503 and "not on PATH" in body["error"]


@pytest.mark.parametrize(
    "fake",
    [
        FakeRun(exc=subprocess.TimeoutExpired("claude", 180)),
        FakeRun(stdout="not json", returncode=1),
        FakeRun(stdout=json.dumps({"is_error": True, "result": "rate limited"})),
        FakeRun(stdout=json.dumps({"is_error": False, "result": "no structured output"})),
    ],
)
def test_cli_errors_give_502(base_url: str, monkeypatch: pytest.MonkeyPatch, fake: FakeRun) -> None:
    monkeypatch.setattr(server.shutil, "which", lambda name: "/usr/bin/claude")
    monkeypatch.setattr(server.subprocess, "run", fake)
    status, body = post(
        base_url + "/api/grade", {"lesson": "T01", "question_id": "T01-q03", "answer": "x"}
    )
    assert status == 502 and body["error"]
    # The server keeps serving after the failure.
    assert get(base_url + "/")[0] == 200


def test_unexpected_error_gives_500_and_server_survives(
    base_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(root: Path, payload: dict[str, Any]) -> NoReturn:
        raise RuntimeError("kaboom")

    monkeypatch.setattr(server, "grade", explode)
    # The route table is built per request, so the patched function is used.
    status, body = post(base_url + "/api/grade", {"lesson": "T01"})
    assert status == 500 and "kaboom" in body["error"]
    assert get(base_url + "/")[0] == 200
