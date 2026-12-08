"""Speech recognition through faster-whisper."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Protocol

from ..config import WhisperConfig
from ..errors import TranscriptionError
from ..logging_setup import get_logger

logger = get_logger(__name__)

__all__ = ["Transcriber", "WhisperTranscriber"]


class Transcriber(Protocol):
    """Anything that can turn a WAV file into text."""

    def transcribe(self, wav_path: Path) -> str:
        ...


class WhisperTranscriber:
    """Local speech-to-text. The model is loaded once and reused."""

    def __init__(self, config: Optional[WhisperConfig] = None) -> None:
        self.config = config or WhisperConfig()
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel  # local import: heavy dependency
            except ImportError as exc:  # pragma: no cover - environment specific
                raise TranscriptionError("faster-whisper is not installed") from exc

            logger.info(
                "loading whisper model %s (%s/%s)",
                self.config.model_size,
                self.config.device,
                self.config.compute_type,
            )
            self._model = WhisperModel(
                self.config.model_size,
                device=self.config.device,
                compute_type=self.config.compute_type,
            )
        return self._model

    def transcribe(self, wav_path: Path) -> str:
        model = self._load()
        try:
            segments, _info = model.transcribe(str(wav_path), vad_filter=True)
            text = " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as exc:
            raise TranscriptionError(f"transcription failed: {exc}") from exc

        if text:
            logger.debug("transcript: %s", text)
        return text
