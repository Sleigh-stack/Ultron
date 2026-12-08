"""Playback backends.

``sounddevice`` plays straight from memory, which is fast and avoids spawning a
process per sentence. On machines where the PortAudio/WASAPI backend is
unavailable, the Windows ``SoundPlayer`` fallback still produces sound.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Optional, Protocol, Sequence

import numpy as np

from ..logging_setup import get_logger

logger = get_logger(__name__)

__all__ = ["Player", "SoundDevicePlayer", "PowerShellPlayer", "FallbackPlayer", "default_player"]


class Player(Protocol):
    """Anything that can play 16-bit PCM samples and block until finished."""

    def play(self, samples: np.ndarray, sample_rate: int, wav_path: Optional[str] = None) -> None:
        ...


class SoundDevicePlayer:
    """In-memory playback through sounddevice; blocks for the full clip."""

    def play(self, samples: np.ndarray, sample_rate: int, wav_path: Optional[str] = None) -> None:
        import sounddevice as sd  # local import: native dependency

        sd.play(samples, sample_rate)
        sd.wait()


class PowerShellPlayer:
    """Last-resort playback of a written file through Windows SoundPlayer."""

    def play(self, samples: np.ndarray, sample_rate: int, wav_path: Optional[str] = None) -> None:
        if not wav_path:
            raise RuntimeError("PowerShell playback requires a file path")
        if sys.platform != "win32":  # pragma: no cover - platform specific
            raise RuntimeError("PowerShell playback is only available on Windows")

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f'(New-Object Media.SoundPlayer "{wav_path}").PlaySync()',
            ],
            check=False,
            creationflags=creation_flags,
        )


class FallbackPlayer:
    """Try each backend in order, returning after the first success."""

    def __init__(self, players: Sequence[Player]) -> None:
        self._players = list(players)

    def play(self, samples: np.ndarray, sample_rate: int, wav_path: Optional[str] = None) -> None:
        last_error: Optional[Exception] = None
        for player in self._players:
            try:
                player.play(samples, sample_rate, wav_path)
                return
            except Exception as exc:
                last_error = exc
                logger.warning("playback backend %s failed: %s", type(player).__name__, exc)
        raise RuntimeError(f"all playback backends failed: {last_error}")


def default_player() -> Player:
    """Build the standard player chain for this platform."""
    players: list[Player] = [SoundDevicePlayer()]
    if sys.platform == "win32":
        players.append(PowerShellPlayer())
    return FallbackPlayer(players)
