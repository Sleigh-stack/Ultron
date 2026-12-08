"""Cinematic voice DSP chain.

Every function here is pure: it takes a mono ``float32`` array and returns a new
one. No files, no devices, no globals — which is what makes the voice profile
testable and reproducible. The stage order and constants are the original
hand-tuned values; only the packaging changed.

Signal path::

    trim silence -> reserve reverb tail -> body layer -> low-mid band
    -> soft drive -> metallic partials -> multi-tap echo -> drive -> normalise
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt  # type: ignore[import-untyped]

from ..config import VoiceProfile

__all__ = [
    "to_mono",
    "normalise",
    "trim_silence",
    "reserve_tail",
    "add_body_layer",
    "add_low_mid_body",
    "soft_drive",
    "add_metallic_resonance",
    "add_echo",
    "to_int16",
    "process_voice",
]


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Collapse stereo input to a single channel."""
    data = np.asarray(audio)
    if data.size == 0:
        raise ValueError("audio buffer is empty")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32, copy=False)


def normalise(audio: np.ndarray) -> np.ndarray:
    """Scale to a peak of 1.0. Silent input is returned unchanged."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 0.0:
        return audio.astype(np.float32, copy=False)
    return (audio / peak).astype(np.float32, copy=False)


def trim_silence(
    audio: np.ndarray,
    sample_rate: int,
    *,
    threshold: float = 0.015,
    lead_pad_s: float = 0.03,
    tail_pad_s: float = 0.35,
) -> np.ndarray:
    """Remove leading and trailing silence, keeping a pad on both ends.

    The generously wide trailing pad is deliberate: quiet final consonants often
    dip below the threshold before the word actually ends, so clipping exactly
    at the last loud sample audibly truncates the last syllable.
    """
    if audio.size == 0:
        return audio

    active = np.where(np.abs(audio) > threshold)[0]
    if active.size == 0:
        return audio

    start = max(0, int(active[0]) - int(sample_rate * lead_pad_s))
    end = min(len(audio), int(active[-1]) + int(sample_rate * tail_pad_s))
    return audio[start:end]


def reserve_tail(audio: np.ndarray, sample_rate: int, seconds: float) -> np.ndarray:
    """Append silence so echo taps decay into real space instead of being cut."""
    if seconds <= 0:
        return audio
    silence = np.zeros(int(sample_rate * seconds), dtype=audio.dtype)
    return np.concatenate([audio, silence])


def add_body_layer(
    audio: np.ndarray,
    sample_rate: int,
    *,
    cutoff_hz: float = 180.0,
    dry: float = 0.78,
    wet: float = 0.38,
) -> np.ndarray:
    """Blend a low-passed copy in to give the voice weight without slowing it."""
    sos = butter(2, cutoff_hz, btype="lowpass", fs=sample_rate, output="sos")
    return (audio * dry + sosfilt(sos, audio) * wet).astype(np.float32, copy=False)


def add_low_mid_body(
    audio: np.ndarray,
    sample_rate: int,
    *,
    band_hz: tuple[float, float] = (120.0, 700.0),
    gain: float = 0.28,
) -> np.ndarray:
    """Reinforce the low-mid band that carries the machine character."""
    low, high = band_hz
    sos = butter(2, [low, high], btype="bandpass", fs=sample_rate, output="sos")
    return (audio + sosfilt(sos, audio) * gain).astype(np.float32, copy=False)


def soft_drive(audio: np.ndarray, amount: float = 1.7) -> np.ndarray:
    """Saturate gently. ``tanh`` adds harmonics without hard clipping."""
    return np.tanh(audio * amount).astype(np.float32, copy=False)


def add_metallic_resonance(
    audio: np.ndarray,
    sample_rate: int,
    partials: tuple[tuple[float, float], ...] = ((73.0, 0.035), (146.0, 0.020), (219.0, 0.010)),
) -> np.ndarray:
    """Ring modulation with a few low partials for a metallic edge."""
    if audio.size == 0:
        return audio
    time_axis = np.arange(len(audio), dtype=np.float32) / sample_rate
    layer = np.zeros_like(audio)
    for frequency, gain in partials:
        layer += np.sin(2 * np.pi * frequency * time_axis, dtype=np.float32) * gain
    return (audio + audio * layer).astype(np.float32, copy=False)


def add_echo(
    audio: np.ndarray,
    sample_rate: int,
    taps: tuple[tuple[float, float], ...] = ((0.075, 0.20), (0.145, 0.11), (0.230, 0.055)),
) -> np.ndarray:
    """Sum delayed copies of the signal into a dark multi-tap tail."""
    if audio.size == 0:
        return audio
    echo = np.zeros_like(audio)
    for delay_s, gain in taps:
        delay = int(sample_rate * delay_s)
        if 0 < delay < len(audio):
            echo[delay:] += audio[:-delay] * gain
    return (audio + echo).astype(np.float32, copy=False)


def to_int16(audio: np.ndarray) -> np.ndarray:
    """Convert a normalised float signal to 16-bit PCM."""
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767).astype(np.int16)


def process_voice(
    audio: np.ndarray,
    sample_rate: int,
    profile: VoiceProfile | None = None,
) -> np.ndarray:
    """Run the complete voice chain and return 16-bit PCM samples."""
    settings = profile or VoiceProfile()

    mono = to_mono(audio)
    if float(np.max(np.abs(mono))) <= settings.silence_threshold:
        raise ValueError("audio contained no speech above the silence threshold")
    mono = normalise(mono)
    mono = trim_silence(
        mono,
        sample_rate,
        threshold=settings.silence_threshold,
        lead_pad_s=settings.lead_pad_s,
        tail_pad_s=settings.tail_pad_s,
    )
    if mono.size == 0:
        raise ValueError("audio contained no speech above the silence threshold")

    mono = reserve_tail(mono, sample_rate, settings.reverb_tail_s)
    mono = add_body_layer(
        mono,
        sample_rate,
        cutoff_hz=settings.body_cutoff_hz,
        dry=settings.body_dry,
        wet=settings.body_wet,
    )
    mono = add_low_mid_body(
        mono,
        sample_rate,
        band_hz=settings.low_mid_range_hz,
        gain=settings.low_mid_gain,
    )
    mono = soft_drive(mono, settings.drive)
    mono = add_metallic_resonance(mono, sample_rate, settings.metallic_partials)
    mono = add_echo(mono, sample_rate, settings.echo_taps)
    mono = soft_drive(mono, settings.final_drive)
    mono = normalise(mono) * settings.output_gain
    return to_int16(mono)
