# Changelog

All notable changes to ULTRON are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.0] — 2026-12-08

### Changed

- Restructured the single-file pipeline into the `ultron` package: `audio`, `asr`, `llm`, `tools`, `voice`,
  with `assistant`, `config`, `errors` and `logging_setup` at the top level.
- Replaced `print()` calls with a `ultron.*` logger hierarchy.
- Configuration moved from module constants to validated `ULTRON_*` environment variables.
- Speech recognition, synthesis and capture now sit behind protocols, so the pipeline is testable without
  hardware.
- Published as an installable package (`pyproject.toml`) with `ultron` and `ultron-text` console scripts.

### Added

- 81 tests covering configuration, DSP, streaming trace filtering, realtime tools, model interaction and turn
  orchestration.
- Typed error hierarchy so each failure mode degrades differently and visibly.
- `tzdata` dependency and a graceful timezone fallback — Windows has no IANA database, and the previous
  version crashed when resolving `Asia/Kolkata`.
- `python -m ultron.diagnostics` for microphone and recognition checks.
- `.env.example` documenting every setting.

### Fixed

- Reasoning-trace filter dropped text when a closing tag arrived split across streaming tokens.
- Silent audio was passed through the voice chain instead of being rejected, producing an all-zero buffer.
- Model failures left the failed user turn in history, so a retry re-sent the same message.

### Removed

- `ultron_voice_v2.py`, `ultron_voice.py`, `brain.py` and `test_voice.py` — all functionality now lives in the
  package (`ultron`, `ultron.text`, `ultron.diagnostics`).

## [0.2.0] — 2026-07-31

### Added

- Continuous listening with `webrtcvad`, pre-roll buffering and silence-based utterance end detection.
- Realtime tool context (time, date, weather) injected as grounded facts per turn.
- Streaming Ollama responses with reasoning-trace stripping.
- Multistage voice DSP chain: body layer, soft drive, metallic resonance, dark echo, peak normalisation.
- Fresh TTS engine per utterance to eliminate the SAPI5 growing-delay bug.

### Changed

- Replaced fixed five-second recording in the main loop with VAD-driven capture.

## [0.1.0] — 2026-07-30

### Added

- First working loop: record, transcribe with faster-whisper, answer with Ollama, speak with pyttsx3.
- Text-only conversation client and a record-and-transcribe smoke check.
- Modelfiles for the terse `ultron-fast` persona.
