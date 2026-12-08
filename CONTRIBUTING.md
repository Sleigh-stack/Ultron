# Contributing to ULTRON

ULTRON is a local, realtime voice loop. Contributions are welcome, with one extra expectation compared to a
typical Python project: **audio changes must be described by ear.**

## Getting set up

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install pytest

python -m pytest          # 81 tests, no microphone or model required
python -m ultron          # the actual voice loop
```

Ollama must be running (`ollama serve`) with a model pulled (`ollama pull llama3.2:3b`).

## Where things live

| Change | Module |
|---|---|
| Capture, VAD, pre-buffer | `ultron/audio/recorder.py` |
| Voice character (body, drive, echo) | `ultron/audio/dsp.py` + `VoiceProfile` |
| Playback backends | `ultron/audio/playback.py` |
| Recognition | `ultron/asr/whisper.py` |
| Prompt, streaming, history | `ultron/llm/` |
| Time/date/weather tools | `ultron/tools/` |
| Speech synthesis | `ultron/voice/speaker.py` |
| Turn order | `ultron/assistant.py` |
| Settings | `ultron/config.py` |

## House rules

1. **Stay local.** No cloud inference, no analytics, no calls home. Realtime tool lookups must remain optional
   and key-free.
2. **One turn at a time.** The blocking design is what keeps ULTRON from transcribing its own voice. If you add
   concurrency, you must preserve that guarantee and prove it.
3. **Do not reuse a `pyttsx3` engine across utterances.** The per-utterance engine is a deliberate fix for the
   SAPI5 growing-delay bug. The docstring in `voice/speaker.py` explains it.
4. **DSP stays pure.** Functions in `audio/dsp.py` take an array and return an array. No files, no devices, no
   globals — that is what makes the voice testable and reproducible.
5. **No `print` in library code.** Use `logging_setup.get_logger(__name__)`.
6. **Typed where it matters.** Public functions carry annotations; errors are typed subclasses of `UltronError`.
7. **Heavy imports stay lazy.** `sounddevice`, `webrtcvad`, `faster-whisper`, `ollama` and `pyttsx3` are
   imported where used, so tests run without hardware.
8. **No recorded audio in commits**, and no microphone captures of other people.

## Describing an audio change

In a pull request that alters the voice or the VAD, include:

- which stage you changed and why,
- what the voice sounded like before and after,
- the microphone and speakers used,
- whether the change affects latency.

## Commits

Conventional commits: `feat:`, `fix:`, `refactor:`, `perf:`, `docs:`, `test:`, `chore:`.

CI runs the test suite on Windows (Python 3.10 and 3.12) and verifies that the package builds and imports on
Linux. A maintainer reviews audio changes with the description above.
