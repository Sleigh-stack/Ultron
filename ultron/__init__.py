"""ULTRON — a fully local voice assistant.

The package is split along the pipeline it implements::

    audio   capture (VAD) and the cinematic voice DSP chain
    asr     speech recognition
    llm     prompt, streaming and reasoning-trace filtering
    tools   realtime facts (time, date, weather)
    voice   text-to-speech synthesis and playback

Entry points: ``python -m ultron`` (voice loop), ``python -m ultron.text``
(text client) and ``python -m ultron.diagnostics`` (microphone and ASR check).
"""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["__version__"]
