"""Text-to-speech with the cinematic voice chain.

A fresh ``pyttsx3`` engine is created for every utterance. That is not laziness:
reusing one SAPI5 engine across many ``save_to_file``/``runAndWait`` calls leaks
event state and each call blocks progressively longer (eventually 10-20s).
Re-creating the engine costs a constant ~0.05-0.2s and removes the compounding
delay entirely.

If anything in the processing chain fails, the speaker still speaks with plain
synthesis — an unreachable voice should never mean a silent assistant.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..audio.dsp import process_voice
from ..audio.playback import Player, default_player
from ..config import TtsConfig, VoiceProfile
from ..errors import SpeechError
from ..logging_setup import get_logger

logger = get_logger(__name__)

__all__ = ["Speaker"]

EngineFactory = Callable[[TtsConfig], object]


class Speaker:
    """Synthesize, process and play a reply, blocking until playback ends."""

    def __init__(
        self,
        config: Optional[TtsConfig] = None,
        profile: Optional[VoiceProfile] = None,
        player: Optional[Player] = None,
        engine_factory: Optional[EngineFactory] = None,
    ) -> None:
        self.config = config or TtsConfig()
        self.profile = profile or VoiceProfile()
        self._player = player or default_player()
        self._engine_factory = engine_factory or self._default_engine

    # ---------------------------------------------------------------- engine

    def _default_engine(self, config: TtsConfig):
        import pyttsx3  # local import: platform driver

        engine = pyttsx3.init(config.driver)
        engine.setProperty("rate", config.rate)
        engine.setProperty("volume", config.volume)
        return engine

    def _synthesize(self, text: str, destination: Path) -> None:
        engine = self._engine_factory(self.config)
        try:
            engine.save_to_file(text, str(destination))
            engine.runAndWait()
        finally:
            try:
                engine.stop()
            except Exception:  # pragma: no cover - driver teardown
                pass

    # ----------------------------------------------------------------- speak

    def speak(self, text: str) -> None:
        """Speak ``text``. Returns only after the audio has finished playing."""
        if not text or not text.strip():
            return

        raw_path: Optional[Path] = None
        processed_path: Optional[Path] = None

        try:
            raw_path = self._temp_path("_raw.wav")
            processed_path = self._temp_path("_proc.wav")

            started = time.perf_counter()
            self._synthesize(text, raw_path)
            logger.debug("synthesis took %.2fs", time.perf_counter() - started)

            if not raw_path.exists() or raw_path.stat().st_size == 0:
                raise SpeechError("the speech engine produced no audio")

            from scipy.io import wavfile  # local import: numerical dependency

            sample_rate, audio = wavfile.read(str(raw_path))
            if audio.size == 0:
                raise SpeechError("the speech engine produced empty audio")

            samples = process_voice(audio, int(sample_rate), self.profile)
            wavfile.write(str(processed_path), int(sample_rate), samples)

            started = time.perf_counter()
            self._player.play(samples, int(sample_rate), str(processed_path))
            logger.debug("playback took %.2fs", time.perf_counter() - started)

        except SpeechError:
            raise
        except Exception as exc:
            logger.warning("voice processing failed (%s); falling back to plain speech", exc)
            self._speak_plain(text, exc)
        finally:
            for path in (raw_path, processed_path):
                if path is not None:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:  # pragma: no cover - best effort
                        logger.debug("could not remove %s", path)

    # --------------------------------------------------------------- helpers

    def _speak_plain(self, text: str, cause: Exception) -> None:
        try:
            engine = self._engine_factory(self.config)
            try:
                engine.say(text)
                engine.runAndWait()
            finally:
                try:
                    engine.stop()
                except Exception:  # pragma: no cover - driver teardown
                    pass
        except Exception as fallback_error:
            raise SpeechError(
                f"speech failed and the fallback also failed: {fallback_error}"
            ) from cause

    @staticmethod
    def _temp_path(suffix: str) -> Path:
        handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        path = Path(handle.name)
        handle.close()
        return path


def silence(duration_s: float, sample_rate: int) -> np.ndarray:
    """Utility used by tests and diagnostics."""
    return np.zeros(int(duration_s * sample_rate), dtype=np.int16)
