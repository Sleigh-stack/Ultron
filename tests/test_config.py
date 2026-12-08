"""Configuration parsing and validation."""

from __future__ import annotations

import pytest

from ultron.config import AudioConfig, UltronConfig
from ultron.errors import ConfigError


def test_defaults_are_usable():
    config = UltronConfig.from_env({})
    assert config.audio.sample_rate == 16000
    assert config.audio.frame_samples == 480
    assert config.audio.frame_bytes == 960
    assert config.llm.model == "llama3.2:3b"
    assert config.location.tz_name == "Asia/Kolkata"
    assert config.log_level == "INFO"


def test_environment_overrides_every_layer():
    config = UltronConfig.from_env(
        {
            "ULTRON_SAMPLE_RATE": "48000",
            "ULTRON_FRAME_MS": "20",
            "ULTRON_VAD_AGGRESSIVENESS": "1",
            "ULTRON_MODEL": "qwen3:4b",
            "ULTRON_OLLAMA_HOST": "http://127.0.0.1:11435",
            "ULTRON_LOCATION_LABEL": "Oslo, Norway",
            "ULTRON_LOCATION_TZ": "Europe/Oslo",
            "ULTRON_LOG_LEVEL": "debug",
        }
    )
    assert config.audio.sample_rate == 48000
    assert config.audio.frame_samples == 960
    assert config.llm.model == "qwen3:4b"
    assert config.llm.ollama_host == "http://127.0.0.1:11435"
    assert config.location.label == "Oslo, Norway"
    assert config.log_level == "DEBUG"


def test_blank_values_fall_back_to_defaults():
    config = UltronConfig.from_env({"ULTRON_MODEL": "   ", "ULTRON_LOG_LEVEL": ""})
    assert config.llm.model == "llama3.2:3b"
    assert config.log_level == "INFO"


@pytest.mark.parametrize(
    "env, message",
    [
        ({"ULTRON_VAD_AGGRESSIVENESS": "9"}, "vad_aggressiveness"),
        ({"ULTRON_MAX_RECORD_S": "0"}, "max_record_s"),
        ({"ULTRON_TTS_RATE": "10"}, "tts_rate"),
        ({"ULTRON_OLLAMA_HOST": "x", "ULTRON_MODEL": ""}, None),
    ],
)
def test_invalid_values_are_rejected(env, message):
    if message is None:
        # A non-numeric port-like value is not validated by design (hosts are opaque).
        assert UltronConfig.from_env(env).llm.ollama_host == "x"
        return
    with pytest.raises(ConfigError) as excinfo:
        UltronConfig.from_env(env)
    assert message.lower() in str(excinfo.value).lower()


def test_non_integer_is_reported_with_the_variable_name():
    with pytest.raises(ConfigError) as excinfo:
        UltronConfig.from_env({"ULTRON_SILENCE_MS": "half"})
    assert "ULTRON_SILENCE_MS" in str(excinfo.value)


def test_audio_config_rejects_unsupported_vad_rate():
    with pytest.raises(ConfigError):
        AudioConfig(sample_rate=44100)


def test_frame_geometry_tracks_sample_rate():
    config = AudioConfig(sample_rate=8000, frame_ms=10)
    assert config.frame_samples == 80
    assert config.frame_bytes == 160
