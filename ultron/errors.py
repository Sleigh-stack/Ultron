"""Typed error hierarchy.

Every failure the assistant can recover from is raised as a subclass of
:class:`UltronError`, so callers can distinguish "the microphone is gone" from
"the model is unreachable" without inspecting message strings.
"""

from __future__ import annotations


class UltronError(Exception):
    """Base class for every error raised by this package."""


class ConfigError(UltronError):
    """An environment variable or configuration value is invalid."""


class AudioDeviceError(UltronError):
    """The audio backend could not open an input or output device."""


class CaptureError(UltronError):
    """An utterance was detected but could not be recorded or written."""


class TranscriptionError(UltronError):
    """Speech recognition failed or produced no usable text."""


class ModelError(UltronError):
    """The local language model could not be reached or returned no reply."""


class SpeechError(UltronError):
    """Text-to-speech synthesis or playback failed."""


class ToolError(UltronError):
    """A realtime tool (time, date, weather) could not produce an answer."""
