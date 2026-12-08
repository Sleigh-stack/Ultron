"""The text client is a thin REPL and should stay one."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Iterable

from ultron.config import LlmConfig
from ultron.llm.brain import UltronBrain
from ultron.text_cli import run_repl
from ultron.tools.realtime import RealtimeTools


class FakeClient:
    def __init__(self, tokens: Iterable[str]) -> None:
        self.tokens = list(tokens)

    def chat(self, **_kwargs: Any):
        for token in self.tokens:
            yield {"message": {"content": token}}


def make_brain(tokens: Iterable[str] = ("Hello", " there")) -> UltronBrain:
    return UltronBrain(LlmConfig(), client=FakeClient(tokens))


def make_tools() -> RealtimeTools:
    return RealtimeTools(fetcher=lambda _url: None, now=lambda: datetime(2026, 12, 8, 9, 5))


def test_answers_until_exit():
    stdin = io.StringIO("hello\nexit\n")
    stdout = io.StringIO()

    run_repl(make_brain(), make_tools(), stdin=stdin, stdout=stdout)
    output = stdout.getvalue()

    assert "ULTRON ONLINE" in output
    assert "ULTRON: Hello there" in output
    assert "ULTRON OFFLINE" in output


def test_eof_ends_the_session():
    stdout = io.StringIO()
    run_repl(make_brain(), make_tools(), stdin=io.StringIO(""), stdout=stdout)
    assert "ULTRON OFFLINE" in stdout.getvalue()


def test_blank_lines_are_ignored():
    stdout = io.StringIO()
    run_repl(make_brain(), make_tools(), stdin=io.StringIO("\n\nquit\n"), stdout=stdout)
    assert stdout.getvalue().count("ULTRON:") == 0


def test_tool_context_is_attached_when_an_intent_is_detected():
    captured: dict[str, Any] = {}

    class RecordingBrain:
        def ask(self, text: str, tool_context: str | None = None) -> str:
            captured["context"] = tool_context
            return "ok"

    run_repl(RecordingBrain(), make_tools(), stdin=io.StringIO("what time is it\nquit\n"), stdout=io.StringIO())
    assert captured["context"].startswith("The current local time")
