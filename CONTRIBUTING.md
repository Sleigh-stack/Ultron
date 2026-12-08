# Contributing to ULTRON

ULTRON is a local, realtime voice loop. Contributions are welcome, with one extra expectation compared to a
typical Python project: **audio changes must be described by ear.**

## Getting set up

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.2:3b
python ultron_voice_v2.py
```

## House rules

1. **Stay local.** No cloud inference, no analytics, no calls home. Realtime tool lookups must remain
   optional and key-free.
2. **One turn at a time.** The loop's blocking design is what keeps ULTRON from transcribing its own voice.
   If you add concurrency, you must preserve that guarantee.
3. **Do not reuse a `pyttsx3` engine across utterances.** The per-utterance engine is a deliberate fix for
   the SAPI5 growing-delay bug — the comment in the source explains it.
4. **Keep the DSP chain inspectable.** Plain NumPy/SciPy stages, named, with the reason documented.
5. **No recorded audio in commits**, and no microphone captures of other people.
6. **Typed where it matters.** Public functions carry annotations; `Optional` paths are handled explicitly.

## Describing an audio change

In a pull request that alters the voice or the VAD, include:

- which stage you changed and why,
- what the voice sounded like before and after,
- the microphone and speakers used,
- whether the change affects latency.

## Commits

Conventional commits: `feat:`, `fix:`, `refactor:`, `perf:`, `docs:`, `chore:`.

CI runs a syntax and import-level check on every pull request. A maintainer reviews audio changes with the
description above.
