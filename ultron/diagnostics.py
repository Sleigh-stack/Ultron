"""Microphone and recognition self-check: ``python -m ultron.diagnostics``.

Records one utterance through the configured VAD settings, prints the duration
and the transcript, then exits. Useful when the assistant is silent and the
cause could be either the device or the model.
"""

from __future__ import annotations

import sys
from typing import Optional, Sequence

from .audio.recorder import VoiceRecorder
from .config import UltronConfig
from .errors import ConfigError, TranscriptionError, UltronError
from .logging_setup import configure_logging


def main(argv: Optional[Sequence[str]] = None) -> int:
    del argv
    try:
        config = UltronConfig.from_env()
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    configure_logging(config.log_level)

    try:
        from .asr.whisper import WhisperTranscriber

        recorder = VoiceRecorder(config.audio)
        transcriber = WhisperTranscriber(config.whisper)

        with recorder:
            print("Speak now...")
            utterance = recorder.listen()

        if utterance is None:
            print("No speech detected.")
            return 1

        try:
            print(f"Captured {utterance.duration_s:.1f}s")
            print("Transcribing...")
            text = transcriber.transcribe(utterance.path)
            print(f"You said: {text or '(nothing recognised)'}")
            return 0 if text else 1
        finally:
            utterance.discard()

    except TranscriptionError as exc:
        print(f"recognition failed: {exc}", file=sys.stderr)
        return 1
    except UltronError as exc:
        print(f"diagnostics failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
