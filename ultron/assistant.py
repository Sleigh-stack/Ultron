"""Turn orchestration.

The loop is deliberately sequential: listen, transcribe, reason, speak, repeat.
One turn at a time is what guarantees the microphone never records the assistant
speaking over itself. Every collaborator is injected, so the whole loop can be
exercised in tests with fakes and no audio hardware.
"""

from __future__ import annotations

from typing import Optional, Protocol

from .asr.whisper import Transcriber
from .audio.recorder import Utterance, VoiceRecorder
from .errors import CaptureError, ModelError, SpeechError, TranscriptionError, UltronError
from .llm.brain import UltronBrain
from .llm.prompts import FALLBACK_REPLY
from .logging_setup import get_logger
from .tools.realtime import RealtimeTools
from .voice.speaker import Speaker

logger = get_logger(__name__)

__all__ = ["Assistant"]


class Recorder(Protocol):
    def start(self) -> None:
        ...

    def stop(self) -> None:
        ...

    def listen(self) -> Optional[Utterance]:
        ...


class Assistant:
    """Wire the pipeline together and run conversations."""

    def __init__(
        self,
        recorder: Recorder,
        transcriber: Transcriber,
        brain: UltronBrain,
        speaker: Speaker,
        tools: RealtimeTools,
    ) -> None:
        self.recorder = recorder
        self.transcriber = transcriber
        self.brain = brain
        self.speaker = speaker
        self.tools = tools

    # ------------------------------------------------------------------ loop

    def run(self) -> None:
        """Run until interrupted. Microphone failures are fatal; turn errors are not."""
        self.recorder.start()
        logger.info("ULTRON voice online")
        try:
            while True:
                self.handle_turn()
        except KeyboardInterrupt:
            logger.info("shutting down")
        finally:
            self.recorder.stop()

    def handle_turn(self) -> bool:
        """Process one turn. Returns ``True`` when a reply was spoken."""
        try:
            utterance = self.recorder.listen()
        except CaptureError as exc:
            logger.error("capture failed: %s", exc)
            return False

        if utterance is None:
            return False

        text = ""
        try:
            text = self.transcriber.transcribe(utterance.path).strip()
        except TranscriptionError as exc:
            logger.error("transcription failed: %s", exc)
        finally:
            utterance.discard()

        if not text:
            return False

        logger.info("user: %s", text)
        reply = self._reply_for(text)

        try:
            self.speaker.speak(reply)
        except SpeechError as exc:
            logger.error("speech failed: %s", exc)
            return False
        return True

    # --------------------------------------------------------------- helpers

    def _reply_for(self, text: str) -> str:
        context = None
        try:
            intent = self.tools.detect(text)
            context = self.tools.context_for(intent) if intent else None
        except UltronError as exc:
            logger.warning("realtime tool failed: %s", exc)

        try:
            return self.brain.ask(text, tool_context=context)
        except ModelError as exc:
            logger.error("model failed: %s", exc)
            return FALLBACK_REPLY


def build_assistant() -> Assistant:
    """Construct the production assistant from environment configuration."""
    from .config import UltronConfig
    from .logging_setup import configure_logging

    config = UltronConfig.from_env()
    configure_logging(config.log_level)

    return Assistant(
        recorder=VoiceRecorder(config.audio),
        transcriber=_lazy_transcriber(config),
        brain=UltronBrain(config.llm),
        speaker=Speaker(config.tts, config.voice),
        tools=RealtimeTools(config.location),
    )


def _lazy_transcriber(config):
    from .asr.whisper import WhisperTranscriber

    return WhisperTranscriber(config.whisper)
