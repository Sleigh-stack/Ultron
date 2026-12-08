"""Microphone capture with WebRTC voice activity detection.

The recorder blocks until one complete utterance has been captured: speech
starts, then trailing silence (or the hard duration cap) ends it. A rolling
pre-buffer keeps the audio from just before the first detected frame, so the
first syllable is never clipped.

Heavy native dependencies (``sounddevice``, ``webrtcvad``, ``scipy``) are
imported lazily so the rest of the package — and its tests — work without
audio hardware.
"""

from __future__ import annotations

import queue
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from ..config import AudioConfig
from ..errors import AudioDeviceError, CaptureError
from ..logging_setup import get_logger

logger = get_logger(__name__)

__all__ = ["Utterance", "VoiceRecorder"]


@dataclass(frozen=True)
class Utterance:
    """A captured recording on disk."""

    path: Path
    sample_rate: int
    duration_s: float

    def discard(self) -> None:
        """Delete the temporary file, ignoring races with the OS cleaner."""
        try:
            self.path.unlink()
        except OSError:  # pragma: no cover - best effort cleanup
            logger.debug("could not remove temporary recording %s", self.path)


class VoiceRecorder:
    """Capture one utterance at a time from the default input device."""

    def __init__(self, config: Optional[AudioConfig] = None) -> None:
        self.config = config or AudioConfig()
        self._queue: "queue.Queue[bytes]" = queue.Queue()
        self._stream = None
        self._pre_buffer: deque[bytes] = deque(
            maxlen=max(1, self.config.pre_buffer_ms // self.config.frame_ms)
        )
        self._silence_frames = max(1, self.config.silence_ms // self.config.frame_ms)
        self._max_frames = int(self.config.max_record_s * 1000 / self.config.frame_ms)
        self._vad = None

    # ------------------------------------------------------------------ setup

    def _ensure_vad(self):
        if self._vad is None:
            import webrtcvad  # local import: native dependency

            self._vad = webrtcvad.Vad(self.config.vad_aggressiveness)
        return self._vad

    def start(self) -> None:
        """Open the microphone stream. Raises :class:`AudioDeviceError`."""
        if self._stream is not None:
            return
        try:
            import sounddevice as sd  # local import: native dependency

            self._stream = sd.RawInputStream(
                samplerate=self.config.sample_rate,
                blocksize=self.config.frame_samples,
                dtype="int16",
                channels=1,
                callback=self._on_audio,
            )
            self._stream.start()
        except Exception as exc:
            self._stream = None
            raise AudioDeviceError(f"could not open the microphone: {exc}") from exc
        logger.debug("microphone stream open at %d Hz", self.config.sample_rate)

    def stop(self) -> None:
        """Close the microphone stream. Safe to call twice."""
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception:  # pragma: no cover - device already gone
            logger.debug("error while closing the microphone stream", exc_info=True)

    def __enter__(self) -> "VoiceRecorder":
        self.start()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.stop()

    # ---------------------------------------------------------------- capture

    def _on_audio(self, indata, _frames, _time_info, status) -> None:
        try:
            self._queue.put(bytes(indata))
        except Exception:  # pragma: no cover - callback must never raise
            pass

    def _drain(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def listen(self) -> Optional[Utterance]:
        """Block until one utterance is captured, or return ``None``."""
        vad = self._ensure_vad()
        self._pre_buffer.clear()
        self._drain()

        logger.info("listening")
        frames: List[bytes] = []
        recording = False
        silence_run = 0
        elapsed_frames = 0

        while True:
            try:
                frame = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if len(frame) != self.config.frame_bytes:
                continue

            try:
                is_speech = bool(vad.is_speech(frame, self.config.sample_rate))
            except Exception:  # pragma: no cover - malformed frame
                is_speech = False

            if not recording:
                self._pre_buffer.append(frame)
                if is_speech:
                    recording = True
                    frames = list(self._pre_buffer)
                    elapsed_frames = len(frames)
                    silence_run = 0
                    logger.debug("speech detected, recording")
                continue

            frames.append(frame)
            elapsed_frames += 1
            silence_run = 0 if is_speech else silence_run + 1

            if silence_run >= self._silence_frames:
                break
            if elapsed_frames >= self._max_frames:
                logger.debug("record cap reached at %ss", self.config.max_record_s)
                break

        if not frames:
            return None
        return self._write(frames)

    def _write(self, frames: List[bytes]) -> Optional[Utterance]:
        try:
            import numpy as np
            from scipy.io import wavfile

            audio = np.frombuffer(b"".join(frames), dtype=np.int16)
            if audio.size == 0:
                return None

            handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            path = Path(handle.name)
            handle.close()
            wavfile.write(str(path), self.config.sample_rate, audio)
            return Utterance(
                path=path,
                sample_rate=self.config.sample_rate,
                duration_s=audio.size / self.config.sample_rate,
            )
        except Exception as exc:
            raise CaptureError(f"could not save the recording: {exc}") from exc


def wait_for(seconds: float) -> None:
    """Small helper used by the loop between retries."""
    time.sleep(seconds)
