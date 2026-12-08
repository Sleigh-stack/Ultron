"""Turn orchestration, with every collaborator replaced by a fake."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytest

from ultron.assistant import Assistant
from ultron.audio.recorder import Utterance
from ultron.errors import CaptureError, ModelError, SpeechError, TranscriptionError
from ultron.llm.prompts import FALLBACK_REPLY


class FakeRecorder:
    def __init__(self, utterances: list[Optional[Utterance]], raise_on_listen: Exception | None = None):
        self._utterances = list(utterances)
        self.raise_on_listen = raise_on_listen
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def listen(self) -> Optional[Utterance]:
        if self.raise_on_listen is not None:
            raise self.raise_on_listen
        return self._utterances.pop(0) if self._utterances else None


class FakeTranscriber:
    def __init__(self, text: str = "hello", error: Exception | None = None):
        self.text = text
        self.error = error
        self.paths: list[Path] = []

    def transcribe(self, wav_path: Path) -> str:
        self.paths.append(wav_path)
        if self.error is not None:
            raise self.error
        return self.text


class FakeBrain:
    def __init__(self, reply: str = "reply", error: Exception | None = None):
        self.reply = reply
        self.error = error
        self.calls: list[dict[str, object]] = []

    def ask(self, text: str, tool_context: str | None = None) -> str:
        self.calls.append({"text": text, "tool_context": tool_context})
        if self.error is not None:
            raise self.error
        return self.reply


class FakeSpeaker:
    def __init__(self, error: Exception | None = None):
        self.spoken: list[str] = []
        self.error = error

    def speak(self, text: str) -> None:
        if self.error is not None:
            raise self.error
        self.spoken.append(text)


class FakeTools:
    def __init__(self, intent: str | None = "time", context: str | None = "It is noon."):
        self.intent = intent
        self.context = context

    def detect(self, text: str) -> str | None:
        return self.intent

    def context_for(self, intent: str | None) -> str | None:
        return self.context


def make_utterance(tmp_path: Path) -> Utterance:
    path = tmp_path / "utterance.wav"
    path.write_bytes(b"RIFF")
    return Utterance(path=path, sample_rate=16000, duration_s=1.0)


@pytest.fixture
def assistant(tmp_path):
    def build(*, text="what time is it", reply="It is noon.", transcriber_error=None,
              brain_error=None, speaker_error=None, intent="time", capture_error=None):
        utterance = make_utterance(tmp_path)
        recorder = FakeRecorder([utterance], raise_on_listen=capture_error)
        transcriber = FakeTranscriber(text, error=transcriber_error)
        brain = FakeBrain(reply, error=brain_error)
        speaker = FakeSpeaker(error=speaker_error)
        tools = FakeTools(intent=intent)
        return (
            Assistant(recorder, transcriber, brain, speaker, tools),
            recorder,
            transcriber,
            brain,
            speaker,
            utterance,
        )

    return build


def test_happy_path_transcribes_asks_and_speaks(assistant):
    subject, recorder, transcriber, brain, speaker, utterance = assistant()

    assert subject.handle_turn() is True
    assert transcriber.paths == [utterance.path]
    assert brain.calls == [{"text": "what time is it", "tool_context": "It is noon."}]
    assert speaker.spoken == ["It is noon."]
    assert not utterance.path.exists()


def test_empty_transcript_skips_the_model(assistant):
    subject, _, _, brain, speaker, _ = assistant(text="   ")
    assert subject.handle_turn() is False
    assert brain.calls == []
    assert speaker.spoken == []


def test_no_utterance_returns_false(assistant):
    subject, recorder, _, brain, _, _ = assistant()
    recorder._utterances.clear()
    assert subject.handle_turn() is False
    assert brain.calls == []


def test_transcription_failure_is_reported_and_recovered(assistant):
    subject, _, _, brain, speaker, utterance = assistant(
        transcriber_error=TranscriptionError("bad audio")
    )
    assert subject.handle_turn() is False
    assert brain.calls == []
    assert not utterance.path.exists()


def test_model_failure_falls_back_to_the_privacy_safe_message(assistant):
    subject, _, _, _, speaker, _ = assistant(brain_error=ModelError("offline"))
    assert subject.handle_turn() is True
    assert speaker.spoken == [FALLBACK_REPLY]


def test_speech_failure_is_contained(assistant):
    subject, _, _, _, _, _ = assistant(speaker_error=SpeechError("no device"))
    assert subject.handle_turn() is False


def test_capture_failure_does_not_end_the_session(assistant):
    subject, _, _, _, _, _ = assistant(capture_error=CaptureError("device gone"))
    assert subject.handle_turn() is False


def test_unknown_intent_skips_tool_context(assistant):
    subject, _, _, brain, _, _ = assistant(intent=None)
    subject.handle_turn()
    assert brain.calls[0]["tool_context"] is None


def test_run_stops_the_recorder_on_interrupt(assistant):
    subject, recorder, _, _, _, _ = assistant()
    recorder.raise_on_listen = KeyboardInterrupt()

    subject.run()

    assert recorder.started is True
    assert recorder.stopped is True
