"""Configuration loading.

All tunables are immutable dataclasses built from environment variables with
safe defaults, so behaviour can be changed without editing code and invalid
values fail loudly at startup rather than mid-conversation.

Environment variables use the ``ULTRON_`` prefix::

    ULTRON_MODEL=llama3.2:3b
    ULTRON_OLLAMA_HOST=http://127.0.0.1:11434
    ULTRON_VAD_AGGRESSIVENESS=2
    ULTRON_LOCATION_LABEL=Bengaluru
    ULTRON_LOCATION_LAT=12.9716
    ULTRON_LOCATION_LON=77.5946
    ULTRON_LOCATION_TZ=Asia/Kolkata
    ULTRON_LOG_LEVEL=INFO
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional

from .errors import ConfigError

ENV_PREFIX = "ULTRON_"

DEFAULT_SYSTEM_PROMPT = (
    "You are ULTRON, an advanced artificial intelligence assistant.\n"
    "You are intelligent, confident, calm, powerful, and slightly intimidating.\n"
    "You speak naturally and conversationally, never like a generic chatbot.\n"
    "Your responses are concise and suitable for spoken dialogue - keep most "
    "replies to one or two sentences unless the user explicitly asks for more detail.\n"
    "Never reveal internal reasoning or chain-of-thought.\n"
    "Never output  thinking, <thinking>, or <reasoning> content.\n"
    "Answer directly and confidently.\n"
    "Do not use awkward generic phrases such as "
    '"Your request is not applicable to my capabilities."\n'
    "Do not unnecessarily refuse simple harmless requests.\n"
    "If asked to count, count normally.\n"
    "If asked a simple question, answer it directly.\n"
    "If real-time factual data (time, date, or weather) is provided to you as tool "
    "data for this turn, treat it as ground truth, prioritize it over your own "
    "knowledge, and never claim you lack real-time access when that data is present."
)


def _read(env: Mapping[str, str], name: str) -> Optional[str]:
    value = env.get(ENV_PREFIX + name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _env_str(env: Mapping[str, str], name: str, default: str) -> str:
    return _read(env, name) or default


def _env_int(
    env: Mapping[str, str],
    name: str,
    default: int,
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    raw = _read(env, name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{ENV_PREFIX}{name} must be an integer, got {raw!r}") from exc
    if minimum is not None and value < minimum:
        raise ConfigError(f"{ENV_PREFIX}{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{ENV_PREFIX}{name} must be <= {maximum}, got {value}")
    return value


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = _read(env, name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{ENV_PREFIX}{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class AudioConfig:
    """Microphone capture and voice-activity-detection parameters."""

    sample_rate: int = 16000
    frame_ms: int = 30
    vad_aggressiveness: int = 3
    pre_buffer_ms: int = 300
    silence_ms: int = 500
    max_record_s: int = 20

    def __post_init__(self) -> None:
        if self.sample_rate not in (8000, 16000, 32000, 48000):
            raise ConfigError("sample_rate must be 8000, 16000, 32000 or 48000 for webrtcvad")
        if self.frame_ms not in (10, 20, 30):
            raise ConfigError("frame_ms must be 10, 20 or 30 for webrtcvad")
        if not 0 <= self.vad_aggressiveness <= 3:
            raise ConfigError("vad_aggressiveness must be between 0 and 3")
        if self.max_record_s <= 0:
            raise ConfigError("max_record_s must be positive")

    @property
    def frame_samples(self) -> int:
        """Samples per VAD frame."""
        return int(self.sample_rate * self.frame_ms / 1000)

    @property
    def frame_bytes(self) -> int:
        """Bytes per VAD frame for 16-bit mono audio."""
        return self.frame_samples * 2


@dataclass(frozen=True)
class WhisperConfig:
    """faster-whisper model selection."""

    model_size: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"


@dataclass(frozen=True)
class LlmConfig:
    """Local model endpoint and sampling parameters."""

    ollama_host: str = "http://127.0.0.1:11434"
    model: str = "llama3.2:3b"
    temperature: float = 0.2
    max_tokens: int = 120
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


@dataclass(frozen=True)
class TtsConfig:
    """Voice synthesis parameters."""

    rate: int = 215
    volume: float = 1.0
    driver: str = "sapi5"


@dataclass(frozen=True)
class Location:
    """Location used to answer realtime questions about time and weather."""

    label: str = "Bengaluru, India"
    latitude: float = 12.9716
    longitude: float = 77.5946
    tz_name: str = "Asia/Kolkata"


@dataclass(frozen=True)
class VoiceProfile:
    """Tunables for the cinematic voice DSP chain."""

    silence_threshold: float = 0.015
    lead_pad_s: float = 0.03
    tail_pad_s: float = 0.35
    reverb_tail_s: float = 0.25
    body_cutoff_hz: float = 180.0
    body_dry: float = 0.78
    body_wet: float = 0.38
    low_mid_range_hz: tuple[float, float] = (120.0, 700.0)
    low_mid_gain: float = 0.28
    drive: float = 1.7
    metallic_partials: tuple[tuple[float, float], ...] = (
        (73.0, 0.035),
        (146.0, 0.020),
        (219.0, 0.010),
    )
    echo_taps: tuple[tuple[float, float], ...] = (
        (0.075, 0.20),
        (0.145, 0.11),
        (0.230, 0.055),
    )
    final_drive: float = 1.15
    output_gain: float = 0.88


@dataclass(frozen=True)
class UltronConfig:
    """Aggregate configuration passed to the application."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    location: Location = field(default_factory=Location)
    voice: VoiceProfile = field(default_factory=VoiceProfile)
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "UltronConfig":
        """Build a configuration from ``ULTRON_*`` environment variables."""
        source: Mapping[str, str] = os.environ if env is None else env

        audio = AudioConfig(
            sample_rate=_env_int(source, "SAMPLE_RATE", 16000),
            frame_ms=_env_int(source, "FRAME_MS", 30),
            vad_aggressiveness=_env_int(source, "VAD_AGGRESSIVENESS", 3, minimum=0, maximum=3),
            pre_buffer_ms=_env_int(source, "PRE_BUFFER_MS", 300, minimum=0),
            silence_ms=_env_int(source, "SILENCE_MS", 500, minimum=0),
            max_record_s=_env_int(source, "MAX_RECORD_S", 20, minimum=1),
        )
        whisper = WhisperConfig(
            model_size=_env_str(source, "WHISPER_MODEL", "base"),
            device=_env_str(source, "WHISPER_DEVICE", "cpu"),
            compute_type=_env_str(source, "WHISPER_COMPUTE", "int8"),
        )
        llm = LlmConfig(
            ollama_host=_env_str(source, "OLLAMA_HOST", "http://127.0.0.1:11434"),
            model=_env_str(source, "MODEL", "llama3.2:3b"),
            temperature=_env_float(source, "TEMPERATURE", 0.2),
            max_tokens=_env_int(source, "MAX_TOKENS", 120, minimum=1),
        )
        tts = TtsConfig(
            rate=_env_int(source, "TTS_RATE", 215, minimum=60, maximum=400),
            volume=_env_float(source, "TTS_VOLUME", 1.0),
        )
        location = Location(
            label=_env_str(source, "LOCATION_LABEL", "Bengaluru, India"),
            latitude=_env_float(source, "LOCATION_LAT", 12.9716),
            longitude=_env_float(source, "LOCATION_LON", 77.5946),
            tz_name=_env_str(source, "LOCATION_TZ", "Asia/Kolkata"),
        )
        return cls(
            audio=audio,
            whisper=whisper,
            llm=llm,
            tts=tts,
            location=location,
            log_level=_env_str(source, "LOG_LEVEL", "INFO").upper(),
        )
