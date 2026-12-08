"""Conversation client behaviour, exercised through a fake Ollama client."""

from __future__ import annotations

from typing import Any, Iterable

import pytest

from ultron.config import LlmConfig
from ultron.errors import ModelError
from ultron.llm import brain as brain_module
from ultron.llm.brain import UltronBrain


class FakeClient:
    """Minimal stand-in for ``ollama.Client``."""

    def __init__(self, tokens: Iterable[str] | Exception) -> None:
        self.tokens = tokens
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any):
        self.calls.append(kwargs)
        if isinstance(self.tokens, Exception):
            raise self.tokens
        for token in self.tokens:
            yield {"message": {"content": token}}


def make_brain(tokens: Iterable[str] | Exception) -> tuple[UltronBrain, FakeClient]:
    client = FakeClient(tokens)
    return UltronBrain(LlmConfig(), client=client), client


def test_reply_is_stored_in_history():
    brain, _ = make_brain(["Hello", " there"])
    assert brain.ask("hi") == "Hello there"
    assert brain.history[-2] == {"role": "user", "content": "hi"}
    assert brain.history[-1] == {"role": "assistant", "content": "Hello there"}


def test_reasoning_traces_are_removed_from_the_reply():
    brain, _ = make_brain(["<thinking>plan</thinking>", "Answer", " only"])
    assert brain.ask("hi") == "Answer only"


def test_tokens_are_streamed_after_filtering():
    brain, _ = make_brain(["<thinking>hidden</thinking>", "Visible"])
    chunks: list[str] = []
    brain.ask("hi", on_token=chunks.append)
    assert "".join(chunks) == "Visible"


def test_tool_context_is_sent_but_never_stored():
    brain, client = make_brain(["ok"])
    brain.ask("weather?", tool_context="It is 20°C.")

    sent = client.calls[0]["messages"]
    assert any("It is 20°C." in message["content"] for message in sent)
    assert all("It is 20°C." not in message["content"] for message in brain.history)


def test_tool_context_sits_immediately_before_the_user_turn():
    brain, client = make_brain(["ok"])
    brain.ask("weather?", tool_context="ground truth")
    sent = client.calls[0]["messages"]
    assert sent[-1]["role"] == "user"
    assert sent[-2]["role"] == "system"
    assert "ground truth" in sent[-2]["content"]


def test_model_failure_raises_and_rolls_back_the_user_turn():
    brain, _ = make_brain(RuntimeError("connection refused"))
    with pytest.raises(ModelError) as excinfo:
        brain.ask("hi")
    assert "connection refused" in str(excinfo.value)
    assert [message["role"] for message in brain.history] == ["system"]


def test_empty_question_is_rejected():
    brain, _ = make_brain(["irrelevant"])
    with pytest.raises(ModelError):
        brain.ask("   ")


def test_empty_reply_uses_the_fallback_string():
    brain, _ = make_brain([])
    assert brain.ask("hi") == brain_module.FALLBACK_REPLY


def test_reset_keeps_only_the_system_prompt():
    brain, _ = make_brain(["a"])
    brain.ask("hi")
    brain.reset()
    assert len(brain.history) == 1
    assert brain.history[0]["role"] == "system"


def test_lazy_client_raises_when_ollama_is_missing(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "ollama", None)
    brain = UltronBrain(LlmConfig())
    with pytest.raises(ModelError):
        brain.ask("hi")
