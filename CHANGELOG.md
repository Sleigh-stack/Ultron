# Changelog

All notable changes to ULTRON are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] — 2026-07-31

### Added

- `ultron_voice_v2.py`: continuous listening with `webrtcvad`, pre-roll buffering and silence-based utterance
  end detection.
- Realtime tool context (time, date, weather) injected as grounded facts per turn.
- Streaming Ollama responses with reasoning-trace stripping.
- Multistage voice DSP chain: body layer, soft drive, metallic resonance, dark echo, peak normalisation.
- Fresh TTS engine per utterance to eliminate the SAPI5 growing-delay bug.

### Changed

- Replaced fixed five-second recording in the main loop with VAD-driven capture.

## [0.1.0] — 2026-07-30

### Added

- `ultron_voice.py`: first working loop — record, transcribe with faster-whisper, answer with Ollama, speak
  with pyttsx3.
- `brain.py`: text-only conversation client.
- `test_voice.py`: record-and-transcribe smoke check.
- Modelfiles for the terse `ultron-fast` persona.
