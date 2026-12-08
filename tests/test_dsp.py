"""Voice DSP chain: each stage is pure, so each stage is testable."""

from __future__ import annotations

import numpy as np
import pytest

from ultron.audio import dsp
from ultron.config import VoiceProfile

SAMPLE_RATE = 16000


def tone(duration_s: float = 0.4, frequency: float = 220.0, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * duration_s), dtype=np.float32) / SAMPLE_RATE
    return (np.sin(2 * np.pi * frequency * t) * amplitude).astype(np.float32)


def test_to_mono_averages_channels():
    stereo = np.stack([np.ones(8, dtype=np.float32), -np.ones(8, dtype=np.float32)], axis=1)
    mono = dsp.to_mono(stereo)
    assert mono.ndim == 1
    assert np.allclose(mono, 0.0)


def test_to_mono_rejects_empty_input():
    with pytest.raises(ValueError):
        dsp.to_mono(np.array([], dtype=np.float32))


def test_normalise_scales_to_unit_peak_and_leaves_silence_alone():
    assert np.isclose(np.max(np.abs(dsp.normalise(tone(amplitude=0.1)))), 1.0)
    silent = np.zeros(16, dtype=np.float32)
    assert np.allclose(dsp.normalise(silent), silent)


def test_trim_silence_keeps_pad_around_speech():
    quiet = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
    audio = np.concatenate([quiet, tone(0.2), quiet])
    trimmed = dsp.trim_silence(audio, SAMPLE_RATE)

    assert len(trimmed) < len(audio)
    # The trailing pad is generous on purpose: final consonants decay quietly.
    assert len(trimmed) > int(SAMPLE_RATE * 0.2)


def test_trim_silence_is_a_noop_for_silence():
    audio = np.zeros(100, dtype=np.float32)
    assert np.array_equal(dsp.trim_silence(audio, SAMPLE_RATE), audio)


def test_reserve_tail_appends_silence():
    audio = tone(0.1)
    padded = dsp.reserve_tail(audio, SAMPLE_RATE, 0.25)
    assert len(padded) == len(audio) + int(SAMPLE_RATE * 0.25)
    assert np.all(padded[len(audio):] == 0)


def test_echo_reproduces_the_input_shifted_by_each_tap():
    impulse = np.zeros(1000, dtype=np.float32)
    impulse[0] = 1.0
    echoed = dsp.add_echo(impulse, SAMPLE_RATE, ((0.01, 0.5),))

    delay = int(SAMPLE_RATE * 0.01)
    assert np.isclose(float(echoed[delay]), 0.5)
    assert np.isclose(float(echoed[0]), 1.0)


def test_soft_drive_is_bounded():
    driven = dsp.soft_drive(np.array([-4.0, 0.0, 4.0], dtype=np.float32), 2.0)
    assert np.all(np.abs(driven) <= 1.0)


def test_to_int16_clips_and_converts():
    converted = dsp.to_int16(np.array([-2.0, 0.0, 2.0], dtype=np.float32))
    assert converted.dtype == np.int16
    assert converted[0] == -32767
    assert converted[1] == 0
    assert converted[2] == 32767


def test_process_voice_returns_audible_pcm():
    audio = np.concatenate(
        [np.zeros(SAMPLE_RATE // 4, dtype=np.float32), tone(0.3), np.zeros(SAMPLE_RATE // 4, dtype=np.float32)]
    )
    result = dsp.process_voice(audio, SAMPLE_RATE)

    assert result.dtype == np.int16
    assert result.size > 0
    assert np.max(np.abs(result)) > 1000


def test_process_voice_is_deterministic():
    audio = tone(0.2)
    first = dsp.process_voice(audio, SAMPLE_RATE)
    second = dsp.process_voice(audio, SAMPLE_RATE)
    assert np.array_equal(first, second)


def test_process_voice_rejects_silence():
    with pytest.raises(ValueError):
        dsp.process_voice(np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)


def test_profile_is_honoured():
    audio = tone(0.3)
    loud = dsp.process_voice(audio, SAMPLE_RATE, VoiceProfile(output_gain=0.9))
    quiet = dsp.process_voice(audio, SAMPLE_RATE, VoiceProfile(output_gain=0.2))
    assert np.max(np.abs(loud)) > np.max(np.abs(quiet))
