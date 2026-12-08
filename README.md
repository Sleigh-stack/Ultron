<div align="center">

<img src="assets/banner.svg" alt="ULTRON — local voice assistant" width="100%">

**A fully local voice loop — speech in, local reasoning, cinematic speech out — with no cloud round trip.**

[![CI](https://github.com/Sleigh-stack/Ultron/actions/workflows/ci.yml/badge.svg)](https://github.com/Sleigh-stack/Ultron/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-3da639.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-81%20passing-22c55e)](#testing)
[![Ollama](https://img.shields.io/badge/Ollama-local%20models-000000?logo=ollama&logoColor=white)](https://ollama.com)
[![Whisper](https://img.shields.io/badge/faster--whisper-ASR-ef4444)](https://github.com/SYSTRAN/faster-whisper)
[![Platform](https://img.shields.io/badge/platform-Windows-0078d4?logo=windows&logoColor=white)](#requirements)

</div>

---

## Overview

ULTRON is a hands-free voice assistant that runs entirely on the local machine. It listens continuously,
detects when you have finished speaking, transcribes with Whisper, asks a local model through Ollama, and
answers in a processed voice shaped deliberately to sound like a machine rather than a screen reader.

Nothing in the main loop touches a cloud service. The only network call is an optional, key-free weather
lookup used as factual context for the current turn.

The project is a **package, not a script**: capture, recognition, reasoning, tool lookup and speech are
separate modules behind small protocols, with the heavy native dependencies imported lazily. That is why the
test suite runs on any machine — no microphone, no model files, no audio hardware.

> **NOTE**
> The voice is the signature. ULTRON does not simply speak SAPI output: each utterance is resampled, given a
> low-frequency body layer, lightly overdriven, passed through a metallic resonant stage, wrapped in a dark
> multi-tap echo, and normalised before playback.

---

## Table of contents

- [Features](#features)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [The voice pipeline](#the-voice-pipeline)
- [Package layout](#package-layout)
- [Design decisions](#design-decisions)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [Roadmap](#roadmap)
- [License](#license)

---

## Features

- **Continuous listening with real-time VAD** — `webrtcvad` at aggressiveness 3 frames 16 kHz mono audio in
  30 ms chunks, with a rolling pre-buffer so the first syllable is never clipped.
- **Local speech recognition** — `faster-whisper` (CTranslate2) on CPU with `int8` compute, loaded once.
- **Local reasoning** — streaming Ollama chat with a persona prompt and a filter that strips ` thinking`
  blocks while they stream, so reasoning never reaches the speaker.
- **Grounded realtime answers** — time, date and weather (Open-Meteo, no key) are injected as factual context
  for one turn only; the weather response is cached for ten minutes.
- **Cinematic voice synthesis** — a multistage DSP chain over SAPI output, as pure NumPy/SciPy functions.
- **Typed error handling** — seven error kinds; a model outage, a dead microphone and a silent synthesiser
  all degrade differently and visibly.
- **Configuration without code edits** — every tunable is a `ULTRON_*` environment variable, validated at
  startup.
- **Testable by construction** — 81 tests, no hardware, no network.
- **No API keys. No accounts. No telemetry.**

---

## Architecture

```mermaid
flowchart LR
  subgraph Capture["audio"]
    Mic["sounddevice<br/>16 kHz mono"] --> VAD["webrtcvad<br/>30 ms frames + pre-roll"]
    VAD --> WAV["Utterance (temp WAV)"]
  end

  WAV --> ASR["asr.WhisperTranscriber<br/>faster-whisper int8"]

  ASR --> Intent["tools.IntentDetector<br/>time · date · weather"]

  Intent -->|"intent"| Tools["tools.RealtimeTools<br/>Open-Meteo, 10 min cache"]
  Intent --> Brain["llm.UltronBrain<br/>Ollama streaming"]

  Tools -->|"one-turn context"| Brain

  Brain --> Filter["llm.ThinkingFilter<br/>hides reasoning traces"]
  Filter --> Speaker["voice.Speaker<br/>pyttsx3 SAPI5"]

  Speaker --> DSP["audio.dsp<br/>trim · body · drive · echo · normalise"]
  DSP --> Play["audio.playback<br/>sounddevice → PowerShell fallback"]
  Play --> Mic
```

**One turn at a time, by design.** The loop is sequential: `listen → transcribe → reason → speak`. That is
what guarantees the microphone never records the assistant's own voice. `voice.Speaker.speak()` blocks until
the echo tail has finished; only then does the loop listen again.

---

## Requirements

| Requirement | Notes |
|---|---|
| Python | 3.10 or newer |
| OS | Windows 10/11 — the voice path uses `pyttsx3`'s `sapi5` driver |
| Microphone | Any input device visible to `sounddevice` |
| Ollama | Running locally on `127.0.0.1:11434` |
| RAM | 8 GB recommended for Whisper `base` plus a 3–4B model |
| Disk | ~1.5 GB for Whisper weights, ~2.5 GB for a quantised 4B model |

| Package | Role |
|---|---|
| `numpy`, `scipy` | Audio buffers, resampling, filter design |
| `sounddevice` | Capture and low-latency playback (PortAudio) |
| `webrtcvad` | Voice activity detection |
| `faster-whisper` | Speech recognition |
| `ollama` | Local model client |
| `pyttsx3` | SAPI5 speech generation |
| `tzdata` | IANA timezone database (Windows ships none) |

---

## Installation

```bash
git clone https://github.com/Sleigh-stack/Ultron.git
cd Ultron

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Or install the package itself, which also provides the `ultron` and `ultron-text` commands:

```bash
pip install -e .
```

Install Ollama from <https://ollama.com>, then pull a model:

```bash
ollama pull llama3.2:3b
```

Optionally build the low-latency persona used by the Modelfiles:

```bash
ollama create ultron-fast -f ultron-fast.Modelfile
ollama create qwen3-ultron-fast -f qwen3-ultron-fast.Modelfile
```

---

## Configuration

Every setting is an environment variable with a validated default. See [`.env.example`](.env.example) for the
full list.

| Variable | Default | Meaning |
|---|---|---|
| `ULTRON_MODEL` | `llama3.2:3b` | Ollama model |
| `ULTRON_OLLAMA_HOST` | `http://127.0.0.1:11434` | Local model endpoint |
| `ULTRON_WHISPER_MODEL` | `base` | faster-whisper size (`tiny`…`large-v3`) |
| `ULTRON_VAD_AGGRESSIVENESS` | `3` | 0 (permissive) – 3 (aggressive filtering) |
| `ULTRON_SILENCE_MS` | `500` | Silence that ends an utterance |
| `ULTRON_MAX_RECORD_S` | `20` | Hard cap on one utterance |
| `ULTRON_PRE_BUFFER_MS` | `300` | Audio retained before speech is detected |
| `ULTRON_TTS_RATE` | `215` | Speech rate |
| `ULTRON_LOCATION_LABEL` | `Bengaluru, India` | Name used in spoken answers |
| `ULTRON_LOCATION_LAT` / `_LON` / `_TZ` | `12.9716` / `77.5946` / `Asia/Kolkata` | Weather location |
| `ULTRON_LOG_LEVEL` | `INFO` | `DEBUG` shows per-stage timings |

Invalid values fail at startup with the variable name in the message, rather than silently misbehaving later.

> **WARNING**
> `ULTRON_VAD_AGGRESSIVENESS=3` in a noisy room will drop speech. Lower it to 2 before assuming the
> recogniser is at fault.

---

## Usage

```bash
python -m ultron                # full voice loop
python -m ultron.text           # text-only conversation (checks model + tools)
python -m ultron.diagnostics    # record one utterance and print the transcript
```

With the package installed, the console scripts `ultron` and `ultron-text` are equivalent to the first two.

Type `exit`, `quit` or `/bye` in the text client to leave. `Ctrl` + `C` stops the voice loop at any point.

---

## The voice pipeline

`audio.dsp.process_voice()` is the signature of this project. Every stage is a pure function of a NumPy array:

1. **Mono + silence gate** — fold channels, reject anything below the speech threshold.
2. **Trim** — remove silence, keeping a generous trailing pad so final consonants are not clipped.
3. **Reserve tail** — pad the end so echo taps decay into real space instead of being cut.
4. **Body layer** — a low-passed copy is blended in for weight without slowing the speech.
5. **Low-mid band** — 120–700 Hz reinforcement, the "chest" of the machine voice.
6. **Soft drive** — `tanh` saturation adds harmonics without hard clipping.
7. **Metallic partials** — ring modulation at 73/146/219 Hz.
8. **Multi-tap echo** — three dark delays at 75/145/230 ms.
9. **Final drive, normalise, output gain** — bounded, deterministic, 16-bit PCM.

Because the chain is pure, `tests/test_dsp.py` can assert on it: the echo delay lands at exactly the right
sample, saturation stays bounded, and the same input always produces the same output.

> **TIP**
> If replies sound muddy, reduce `body_wet` in `VoiceProfile` before widening the band-pass — the low end is
> what consumes headroom.

---

## Package layout

```
Ultron/
├── ultron/
│   ├── __main__.py          # python -m ultron (voice loop)
│   ├── assistant.py         # turn orchestration + build_assistant()
│   ├── text_cli.py          # python -m ultron.text
│   ├── diagnostics.py       # python -m ultron.diagnostics
│   ├── config.py            # dataclasses, env parsing, validation
│   ├── errors.py            # typed error hierarchy
│   ├── logging_setup.py     # package logger configuration
│   ├── audio/
│   │   ├── recorder.py      # VAD-gated capture → Utterance
│   │   ├── dsp.py           # pure voice-chain functions
│   │   └── playback.py      # sounddevice → PowerShell fallback
│   ├── asr/whisper.py       # faster-whisper transcriber
│   ├── llm/
│   │   ├── brain.py         # streaming chat, history, rollback on failure
│   │   ├── prompts.py       # system prompt and templates
│   │   └── thinking.py      # streaming reasoning-trace filter
│   ├── tools/
│   │   ├── realtime.py      # intent detection + context builder
│   │   └── weather.py       # WMO codes and Open-Meteo formatting
│   └── voice/speaker.py     # TTS + DSP + playback
├── tests/                   # 81 tests, no hardware or network
├── ultron-fast.Modelfile
├── qwen3-ultron-fast.Modelfile
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

---

## Design decisions

**A fresh `pyttsx3` engine per utterance.** Reusing one SAPI5 engine across many `save_to_file`/`runAndWait`
calls leaks driver event state and each call blocks progressively longer — eventually 10–20 s. Re-creating the
engine costs a constant ~0.05–0.2 s and removes the compounding delay entirely.

**Tool context is request-scoped.** Time, date and weather are inserted into the outgoing message list and
never appended to stored history, so yesterday's weather cannot contaminate next week's conversation.

**Failures roll back.** When a model request fails, the dangling user turn is removed from history, so a retry
does not send the same message twice.

**Fallbacks are visible.** Voice processing failure falls back to plain synthesis and logs a warning; playback
falls back from `sounddevice` to Windows `SoundPlayer`; the assistant answers with an explicit fallback line
when the model is unreachable. Nothing fails silently.

**Native dependencies are imported lazily.** `sounddevice`, `webrtcvad`, `faster-whisper`, `ollama` and
`pyttsx3` are imported where they are used, so the package imports and tests cleanly on a machine with no
audio stack.

---

## Testing

```bash
pip install -r requirements.txt
pip install pytest
python -m pytest
```

81 tests, no microphone, no model, no network:

| Area | What is verified |
|---|---|
| `test_config.py` | defaults, env overrides, invalid values, VAD frame geometry |
| `test_dsp.py` | every stage, echo timing, determinism, silence rejection, profile effects |
| `test_thinking.py` | trace removal, tags split across tokens, unterminated blocks, stray brackets |
| `test_tools.py` | intent classification, weather formatting, caching, failure wording |
| `test_brain.py` | streaming, rollback on failure, request-scoped tool context |
| `test_assistant.py` | happy path, empty transcript, each failure mode, clean teardown |
| `test_text_cli.py` | REPL loop, EOF, blank lines, intent wiring |

CI runs the suite on Windows for Python 3.10 and 3.12, and separately verifies that the package builds,
installs and imports on Linux.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `could not open the microphone` | No input device visible to PortAudio. Fix it with `pip install sounddevice` and check the default device. |
| Nothing is transcribed | Wrong input device. List them with `python -c "import sounddevice; print(sounddevice.query_devices())"` |
| Transcript is truncated at the start | Increase `ULTRON_PRE_BUFFER_MS` |
| It answers its own voice | Playback did not finish; do not shorten the echo tail below the listen window |
| `model request failed: Connection refused` | Ollama is not running — start it with `ollama serve` |
| Times are wrong by hours | `tzdata` missing; install it, or set `ULTRON_LOCATION_TZ` to your zone |
| First reply takes many seconds | The model is loading into memory. Subsequent turns are faster |

---

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Audio changes need a listening note, not just a diff.

> **CAUTION**
> This project captures microphone audio. Do not commit recordings of other people, and keep the temporary
> WAV cleanup intact — it is the only thing between a test run and a stray file on disk.

---

## Roadmap

- [ ] Wake-word gating to replace always-on VAD
- [ ] Streaming TTS so the first words play before synthesis finishes
- [ ] Pluggable tool registry (timers, system control) behind the existing `RealtimeTools` seam
- [ ] Session transcripts with per-stage latency metrics
- [ ] Cross-platform voice path (macOS `nsss`, Linux `espeak`) behind the `TtsConfig.driver` setting

---

## License

[MIT](LICENSE) © 2026 Vedant.

---

<div align="center">
<sub>Runs on your machine. Listens with your microphone. Sends nothing anywhere unless you ask for the weather.</sub>
</div>
