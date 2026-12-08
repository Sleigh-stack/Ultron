<div align="center">

<img src="assets/banner.svg" alt="ULTRON — local voice assistant" width="100%">

**A fully local voice loop — speech in, LLM reasoning, cinematic speech out — with no cloud round trip.**

[![CI](https://github.com/Sleigh-stack/Ultron/actions/workflows/ci.yml/badge.svg)](https://github.com/Sleigh-stack/Ultron/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-not%20selected-6b7280.svg)](#license)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/Ollama-local%20models-000000?logo=ollama&logoColor=white)](https://ollama.com)
[![Whisper](https://img.shields.io/badge/faster--whisper-ASR-ef4444)](https://github.com/SYSTRAN/faster-whisper)
[![Platform](https://img.shields.io/badge/platform-Windows-0078d4?logo=windows&logoColor=white)](#requirements)

</div>

---

## Overview

ULTRON is a hands-free voice assistant that runs entirely on the local machine. It listens continuously,
detects when you have finished speaking, transcribes with Whisper, asks a local model through Ollama, and
answers in a processed voice that was shaped deliberately to sound like a machine rather than a screen
reader.

Nothing in the main loop touches a cloud service. The only network calls are optional realtime lookups
(time, date and weather) used as tool context for the model.

> **NOTE**
> The voice is the interesting part. ULTRON does not simply speak SAPI output: each utterance is resampled,
> given a low-frequency body layer, lightly overdriven, passed through a metallic resonant stage, wrapped in
> a dark echo, and normalised before playback.

---

## Table of contents

- [Features](#features)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [The voice pipeline](#the-voice-pipeline)
- [Project structure](#project-structure)
- [Scripts](#scripts)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [Roadmap](#roadmap)
- [License](#license)

---

## Features

- **Continuous listening with real-time VAD** — `webrtcvad` at aggressiveness 3 frames 16 kHz mono audio in
  30 ms chunks, with a pre-roll buffer so the first syllable is never clipped.
- **Local speech recognition** — `faster-whisper` (CTranslate2) on CPU with `int8` compute.
- **Local reasoning** — Ollama chat completions with streaming, plus a custom Modelfile that keeps replies
  short and forbids chain-of-thought leakage.
- **Realtime tool context** — time, date and weather (Open-Meteo, no key required) are injected as grounded
  facts for the turn so the model cannot claim it lacks realtime access.
- **Cinematic voice synthesis** — a multistage DSP chain over SAPI output: resample → low-frequency body →
  soft saturation → metallic resonance → dark echo → peak normalise.
- **Barge-in control** — playback blocks until the echo tail finishes, so the microphone never transcribes
  ULTRON's own voice.
- **Fresh TTS engine per utterance** — a deliberate fix for the SAPI5 "growing delay" bug, where a reused
  `pyttsx3` engine blocks progressively longer with every call.
- **No API keys.** No accounts. No telemetry.

---

## Architecture

```mermaid
flowchart LR
  Mic["Microphone<br/>sounddevice 16 kHz mono"] --> VAD["webrtcvad<br/>30 ms frames<br/>pre-roll buffer"]
  VAD -->|"utterance complete"| WAV["temp WAV"]
  WAV --> ASR["SpeechRecognizer<br/>faster-whisper CPU int8"]
  ASR --> Intent["ToolProvider.detect_intent()"]
  Intent -->|"time / date / weather"| Tools["Open-Meteo<br/>no key required"]
  Intent --> Brain["UltronBrain<br/>Ollama streaming"]
  Tools --> Brain
  Brain --> Strip["_strip_thinking()<br/>removes reasoning traces"]
  Strip --> TTS["Speaker<br/>pyttsx3 SAPI5"]
  TTS --> DSP["DSP chain<br/>resample · body · drive<br/>resonance · echo · normalise"]
  DSP --> Out["Playback"]
  Out --> Mic
```

**State machine:** `idle → listening → transcribing → thinking → speaking → idle`.
The loop is single-threaded on purpose: one turn at a time keeps the microphone honest.

---

## Requirements

| Requirement | Notes |
|---|---|
| Python | 3.10 or newer (zoneinfo, `match`-era syntax) |
| OS | Windows 10/11 — the voice path uses `pyttsx3`'s `sapi5` driver |
| Microphone | Any input device visible to `sounddevice` |
| Ollama | Running locally on `127.0.0.1:11434` |
| RAM | 8 GB recommended for Whisper `base` + a 3–4B model |
| Disk | ~1.5 GB for Whisper weights, plus ~2.5 GB for a quantised 4B model |

Python dependencies:

| Package | Role |
|---|---|
| `numpy`, `scipy` | Audio buffers, resampling, filter design |
| `sounddevice` | Capture and low-latency playback (PortAudio) |
| `webrtcvad` | Voice activity detection |
| `faster-whisper` | Speech recognition |
| `ollama` | Local model client |
| `pyttsx3` | SAPI5 speech generation |

---

## Installation

```bash
git clone https://github.com/Sleigh-stack/Ultron.git
cd Ultron

python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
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

Configuration is a small set of constants at the top of `ultron_voice_v2.py` — there is no environment file
to manage and no secrets to supply.

| Constant | Default | Meaning |
|---|---|---|
| `SAMPLE_RATE` | `16000` | Capture rate; VAD requires 8/16/32/48 kHz |
| `FRAME_MS` | `30` | VAD frame size |
| `VAD_AGGRESSIVENESS` | `3` | 0 (permissive) – 3 (aggressive filtering) |
| `PRE_BUFFER_MS` | `300` | Audio retained before speech is detected |
| `SILENCE_MS` | `500` | Silence that ends an utterance |
| `MAX_RECORD_S` | `20` | Hard cap on a single utterance |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Local model endpoint |
| `OLLAMA_MODEL` | `llama3.2:3b` | Default chat model |
| `BENGALURU_*` | — | Location used for time/date/weather tool answers |

> **WARNING**
> `VAD_AGGRESSIVENESS = 3` in a noisy room will drop speech. Lower it to 2 before assuming the recogniser is
> at fault.

---

## Usage

Full voice loop:

```bash
python ultron_voice_v2.py
```

Text-only conversation (fastest way to check the model and persona):

```bash
python brain.py
```

Microphone and transcription check only:

```bash
python test_voice.py     # records 5 s to voice.wav and prints the transcript
```

Type `exit`, `quit` or `/bye` in the text client to leave. `Ctrl` + `C` stops the voice loop at any point.

---

## The voice pipeline

`Speaker.speak()` in `ultron_voice_v2.py` is the signature of this project. Per utterance:

1. **Generate** — a fresh `pyttsx3` engine writes SAPI5 audio to a temp WAV.
2. **Load and fold** — read with `scipy.io.wavfile`, average to mono, convert to float32.
3. **Resample** to the processing rate.
4. **Body layer** — a low-passed copy is mixed in to give the voice weight.
5. **Drive** — soft saturation adds harmonics without hard clipping.
6. **Resonance** — a band-passed stage adds the metallic character.
7. **Echo** — a short dark delay tail, timed so it never smears the next word.
8. **Normalise and play** — peak-normalised, played with `sounddevice`, blocking until the tail ends.

Every stage is a plain NumPy/SciPy operation, so the chain is inspectable and tunable. Timing is printed per
utterance (`[Timing] TTS generation: …`) — useful when the machine is under load.

> **TIP**
> If replies sound muddy, reduce the body-layer gain before widening the band-pass; the low end is what
> consumes headroom.

---

## Project structure

```
Ultron/
├── assets/
│   └── banner.svg
├── ultron_voice_v2.py        # the full pipeline: VAD → ASR → tools → LLM → TTS → DSP
├── ultron_voice.py           # first working loop: fixed 5 s recording, no VAD
├── brain.py                  # text-only CLI against the local model
├── test_voice.py             # record + transcribe smoke check
├── ultron-fast.Modelfile     # qwen3:4b persona, terse answers
├── qwen3-ultron-fast.Modelfile
├── requirements.txt
└── README.md
```

`ultron_voice.py` is kept as the reference implementation of the simple loop; `ultron_voice_v2.py` is the
one to use and extend.

---

## Scripts

| Command | Purpose |
|---|---|
| `python ultron_voice_v2.py` | Full voice assistant |
| `python ultron_voice.py` | Legacy fixed-window loop |
| `python brain.py` | Text-only conversation |
| `python test_voice.py` | Microphone + Whisper check |

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Nothing is transcribed | Wrong input device. List devices with `python -c "import sounddevice; print(sounddevice.query_devices())"` |
| Transcript is truncated at the start | Increase `PRE_BUFFER_MS` |
| It answers its own voice | Playback did not finish; the echo tail is longer than the next listen window |
| `Connection refused` on port 11434 | Ollama is not running — start it with `ollama serve` |
| First reply takes many seconds | Model is loading into memory. Subsequent turns are faster |
| SAPI voices sound thin | The processing chain assumes a SAPI5 voice; try a different installed voice |

---

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Audio changes need a listening note, not just a diff.

> **CAUTION**
> This project captures microphone audio. Do not commit recordings of other people, and keep the temp WAV
> handling intact — it is the only thing standing between a test run and a stray file on disk.

---

## Roadmap

- [ ] Split the single pipeline file into a package (`audio/`, `asr/`, `brain/`, `voice/`, `tools/`)
- [ ] Wake-word gating to replace always-on VAD
- [ ] Streaming TTS so the first words play before synthesis finishes
- [ ] Configurable location and units instead of Bengaluru constants
- [ ] Automated tests for the DSP chain using synthetic signals

---

## License

No license has been selected for this repository, so all rights are reserved. Open an issue if you need a
specific license for reuse.

---

<div align="center">
<sub>Runs on your machine. Listens with your microphone. Sends nothing anywhere unless you ask for the weather.</sub>
</div>
