import os
import re
import time
import json
import queue
import tempfile
import subprocess
import urllib.request
import urllib.error
import urllib.parse
from collections import deque
from datetime import datetime
from typing import Optional, List, Dict

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover - Python < 3.9 fallback
    ZoneInfo = None

import numpy as np
import sounddevice as sd
import webrtcvad
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
from faster_whisper import WhisperModel
import ollama
import pyttsx3


# =========================================================
# CONFIG
# =========================================================

SAMPLE_RATE = 16000
FRAME_MS = 30
VAD_AGGRESSIVENESS = 3
PRE_BUFFER_MS = 300
SILENCE_MS = 500
MAX_RECORD_S = 20

OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_MODEL = "llama3.2:3b"

# ULTRON is physically "located" in Bengaluru for all real-time tool answers.
BENGALURU_LAT = 12.9716
BENGALURU_LON = 77.5946
BENGALURU_TZ_NAME = "Asia/Kolkata"

SYSTEM_PROMPT = (
    "You are ULTRON, an advanced artificial intelligence assistant.\n"
    "You are intelligent, confident, calm, powerful, and slightly intimidating.\n"
    "You speak naturally and conversationally, never like a generic chatbot.\n"
    "Your responses are concise and suitable for spoken dialogue - keep most "
    "replies to one or two sentences unless the user explicitly asks for more detail.\n"
    "Never reveal internal reasoning or chain-of-thought.\n"
    "Never output <think>, <thinking>, or <reasoning> content.\n"
    "Answer directly and confidently.\n"
    "Do not use awkward generic phrases such as "
    "\"Your request is not applicable to my capabilities.\"\n"
    "Do not unnecessarily refuse simple harmless requests.\n"
    "If asked to count, count normally.\n"
    "If asked a simple question, answer it directly.\n"
    "If real-time factual data (time, date, or weather) is provided to you as tool "
    "data for this turn, treat it as ground truth, prioritize it over your own "
    "knowledge, and never claim you lack real-time access when that data is present."
)


# =========================================================
# REAL-TIME TOOLS: TIME / DATE / WEATHER (Bengaluru, India)
# =========================================================

_WEATHER_CODE_DESCRIPTIONS: Dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snow fall",
    73: "moderate snow fall",
    75: "heavy snow fall",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def _describe_weather_code(code: Optional[int]) -> str:
    if code is None:
        return "unknown conditions"
    try:
        return _WEATHER_CODE_DESCRIPTIONS.get(int(code), "unknown conditions")
    except (TypeError, ValueError):
        return "unknown conditions"


class ToolProvider:
    """Supplies real-time factual context (current time, current date, and
    weather/forecast) for Bengaluru, India. Callers must treat everything
    returned here as EPHEMERAL context for a single Ollama request - it must
    never be permanently appended to conversation history."""

    WEATHER_CACHE_TTL_S = 600  # 10 minutes - keeps API calls efficient

    _TIME_KEYWORDS = (
        "what time", "current time", "time is it", "tell me the time",
        "what's the time", "whats the time",
    )
    _DATE_KEYWORDS = (
        "what date", "today's date", "todays date", "what day", "current date",
        "what's the date", "whats the date", "tell me the date", "day is it",
    )
    _WEATHER_KEYWORDS = (
        "weather", "rain", "raining", "rainy", "temperature", "forecast",
        "hot outside", "cold outside", "sunny", "cloudy", "humidity",
        "how hot", "how cold", "umbrella",
    )

    def __init__(
        self,
        lat: float = BENGALURU_LAT,
        lon: float = BENGALURU_LON,
        tz_name: str = BENGALURU_TZ_NAME,
    ) -> None:
        self.lat = lat
        self.lon = lon
        self.tz_name = tz_name
        self._tz = ZoneInfo(tz_name) if ZoneInfo is not None else None
        self._weather_cache: Optional[dict] = None
        self._weather_cache_time: float = 0.0

    def _now(self) -> datetime:
        if self._tz is not None:
            return datetime.now(self._tz)
        return datetime.now()

    def get_current_time_str(self) -> str:
        now = self._now()
        formatted = now.strftime("%I:%M %p").lstrip("0")
        return formatted if formatted else now.strftime("%I:%M %p")

    def get_current_date_str(self) -> str:
        now = self._now()
        return now.strftime("%A, %d %B %Y")

    def detect_intent(self, text: str) -> Optional[str]:
        """Naturally detects whether the user is asking about time, date,
        or weather (current / today / tomorrow / upcoming forecast)."""
        lower = text.lower().strip()
        if not lower:
            return None

        if any(k in lower for k in self._TIME_KEYWORDS):
            return "time"

        if any(k in lower for k in self._DATE_KEYWORDS):
            return "date"

        if any(k in lower for k in self._WEATHER_KEYWORDS):
            if "tomorrow" in lower:
                return "weather_tomorrow"
            if any(k in lower for k in ("weekend", "upcoming", "next few days", "this week")):
                return "weather_forecast"
            if "today" in lower:
                return "weather_today"
            return "weather_current"

        return None

    def _fetch_weather_json(self) -> Optional[dict]:
        now_ts = time.monotonic()
        if (
            self._weather_cache is not None
            and (now_ts - self._weather_cache_time) < self.WEATHER_CACHE_TTL_S
        ):
            return self._weather_cache

        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={self.lat}&longitude={self.lon}"
            "&current=temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m"
            "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"
            f"&timezone={urllib.parse.quote(self.tz_name)}"
            "&forecast_days=3"
        )

        try:
            with urllib.request.urlopen(url, timeout=4) as response:
                raw = response.read()
            data = json.loads(raw.decode("utf-8"))
            self._weather_cache = data
            self._weather_cache_time = now_ts
            return data
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            print(f"Weather API error: {e}")
            return None
        except Exception as e:
            print(f"Unexpected weather error: {e}")
            return None

    def _weather_context(self, intent: str) -> str:
        data = self._fetch_weather_json()
        if not data:
            return "Weather data is currently unavailable due to a network or API issue."

        try:
            if intent == "weather_current":
                current = data.get("current", {})
                temp = current.get("temperature_2m")
                humidity = current.get("relative_humidity_2m")
                desc = _describe_weather_code(current.get("weather_code"))

                parts = [f"Current weather in Bengaluru: {desc}"]
                if temp is not None:
                    parts.append(f"temperature {temp}°C")
                if humidity is not None:
                    parts.append(f"humidity {humidity}%")
                return ", ".join(parts) + "."

            daily = data.get("daily", {})
            dates = daily.get("time", [])
            codes = daily.get("weather_code", [])
            tmax = daily.get("temperature_2m_max", [])
            tmin = daily.get("temperature_2m_min", [])
            precip_prob = daily.get("precipitation_probability_max", [])

            if intent == "weather_today":
                idx, label = 0, "today"
            elif intent == "weather_tomorrow":
                idx, label = 1, "tomorrow"
            else:
                idx, label = None, "the next few days"

            if idx is not None:
                if idx >= len(dates):
                    return "Forecast data for that day is currently unavailable."
                desc = _describe_weather_code(codes[idx] if idx < len(codes) else None)
                hi = tmax[idx] if idx < len(tmax) else None
                lo = tmin[idx] if idx < len(tmin) else None
                rain = precip_prob[idx] if idx < len(precip_prob) else None

                parts = [f"Forecast for {label} in Bengaluru: {desc}"]
                if hi is not None and lo is not None:
                    parts.append(f"high {hi}°C, low {lo}°C")
                if rain is not None:
                    parts.append(f"chance of rain {rain}%")
                return ", ".join(parts) + "."

            lines = []
            for i in range(min(3, len(dates))):
                desc = _describe_weather_code(codes[i] if i < len(codes) else None)
                hi = tmax[i] if i < len(tmax) else None
                lo = tmin[i] if i < len(tmin) else None
                lines.append(f"{dates[i]}: {desc}, high {hi}°C, low {lo}°C")
            return "Upcoming Bengaluru forecast - " + "; ".join(lines) + "."

        except Exception as e:
            print(f"Weather parsing error: {e}")
            return "Weather data could not be parsed."

    def get_tool_context(self, intent: Optional[str]) -> Optional[str]:
        """Returns a short factual string to hand to the model for THIS
        request only. Never store this in permanent conversation history."""
        if intent == "time":
            return f"The current local time in Bengaluru, India is {self.get_current_time_str()}."
        if intent == "date":
            return f"Today's date in Bengaluru, India is {self.get_current_date_str()}."
        if intent and intent.startswith("weather"):
            return self._weather_context(intent)
        return None


# =========================================================
# VOICE RECORDER
# =========================================================

class VoiceRecorder:
    """Continuously listens to the microphone and captures a single
    utterance at a time using WebRTC VAD with a rolling pre-buffer
    so the first spoken word is never clipped."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        frame_ms: int = FRAME_MS,
        aggressiveness: int = VAD_AGGRESSIVENESS,
        pre_buffer_ms: int = PRE_BUFFER_MS,
        silence_ms: int = SILENCE_MS,
        max_record_s: int = MAX_RECORD_S,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_size = int(sample_rate * frame_ms / 1000)
        self.frame_bytes = self.frame_size * 2  # int16 mono

        self.vad = webrtcvad.Vad(aggressiveness)

        pre_buffer_frames = max(1, pre_buffer_ms // frame_ms)
        self.pre_buffer: deque = deque(maxlen=pre_buffer_frames)

        self.silence_frames_threshold = max(1, silence_ms // frame_ms)
        self.max_frames = int(max_record_s * 1000 / frame_ms)

        self.audio_queue: "queue.Queue[bytes]" = queue.Queue()
        self.stream: Optional[sd.RawInputStream] = None

    def _callback(self, indata, frames, time_info, status) -> None:
        try:
            self.audio_queue.put(bytes(indata))
        except Exception:
            pass

    def start_stream(self) -> None:
        self.stream = sd.RawInputStream(
            samplerate=self.sample_rate,
            blocksize=self.frame_size,
            dtype="int16",
            channels=1,
            callback=self._callback,
        )
        self.stream.start()

    def stop_stream(self) -> None:
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def _drain_queue(self) -> None:
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    def listen_for_utterance(self) -> Optional[str]:
        """Blocks until one full utterance is captured (speech start
        detected, then trailing silence). Returns the path to a temporary
        WAV file, or None if nothing usable was recorded.

        IMPORTANT: this must only be called AFTER any prior TTS playback has
        fully completed (see main loop) so the microphone never starts a new
        recording while ULTRON is still speaking."""

        print("\U0001F3A4 Listening...")
        self.pre_buffer.clear()
        self._drain_queue()

        recording_frames: List[bytes] = []
        is_recording = False
        silence_count = 0
        frame_count = 0
        announced_recording = False

        while True:
            try:
                frame = self.audio_queue.get(timeout=1)
            except queue.Empty:
                continue

            if len(frame) != self.frame_bytes:
                continue

            try:
                is_speech = self.vad.is_speech(frame, self.sample_rate)
            except Exception:
                is_speech = False

            if not is_recording:
                self.pre_buffer.append(frame)
                if is_speech:
                    is_recording = True
                    recording_frames = list(self.pre_buffer)
                    frame_count = len(recording_frames)
                    silence_count = 0
                    if not announced_recording:
                        print("Recording...")
                        announced_recording = True
            else:
                recording_frames.append(frame)
                frame_count += 1

                if is_speech:
                    silence_count = 0
                else:
                    silence_count += 1

                if silence_count >= self.silence_frames_threshold:
                    break
                if frame_count >= self.max_frames:
                    break

        if not recording_frames:
            return None

        return self._save_wav(recording_frames)

    def _save_wav(self, frames: List[bytes]) -> Optional[str]:
        try:
            raw = b"".join(frames)
            audio = np.frombuffer(raw, dtype=np.int16)
            if audio.size == 0:
                return None

            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_path = tmp.name
            tmp.close()

            wavfile.write(tmp_path, self.sample_rate, audio)
            return tmp_path
        except Exception as e:
            print(f"Recording save error: {e}")
            return None


# =========================================================
# SPEECH RECOGNITION
# =========================================================

class SpeechRecognizer:
    """Wraps Faster Whisper for local speech-to-text transcription."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        print("Loading Whisper...")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, wav_path: str) -> str:
        try:
            segments, _info = self.model.transcribe(wav_path, vad_filter=True)
            text = " ".join(segment.text.strip() for segment in segments).strip()
            return text
        except Exception as e:
            print(f"Whisper error: {e}")
            return ""


# =========================================================
# ULTRON BRAIN (OLLAMA)
# =========================================================

class UltronBrain:
    """Handles conversation with the local Ollama model.

    Real-time tool context (time/date/weather) can be passed in per-request
    via `tool_context`. That context is inserted only into the message list
    sent to Ollama for THIS call - it is never appended to `self.history`,
    so conversation history stays clean and tool data never permanently
    pollutes it."""

    _HIDDEN_TAGS = ("think", "thinking", "reasoning")

    _HIDDEN_TAG_PATTERN = re.compile(
        r"<\s*(think|thinking|reasoning)\s*>.*?<\s*/\s*\1\s*>",
        re.IGNORECASE | re.DOTALL,
    )
    _UNCLOSED_HIDDEN_TAG_PATTERN = re.compile(
        r"<\s*(think|thinking|reasoning)\s*>.*",
        re.IGNORECASE | re.DOTALL,
    )

    def __init__(self, host: str = OLLAMA_HOST, model: str = OLLAMA_MODEL) -> None:
        self.client = ollama.Client(host=host)
        self.model = model
        self.history: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    @classmethod
    def _strip_thinking(cls, text: str) -> str:
        """Removes <think>...</think> or similar reasoning blocks completely,
        including an unclosed trailing block if the stream ended mid-tag."""
        cleaned = cls._HIDDEN_TAG_PATTERN.sub("", text)
        cleaned = cls._UNCLOSED_HIDDEN_TAG_PATTERN.sub("", cleaned)
        return cleaned.strip()

    def ask(self, text: str, tool_context: Optional[str] = None) -> str:
        # The real user turn IS stored permanently.
        self.history.append({"role": "user", "content": text})

        # Build the request-only message list. Tool context (if any) is
        # inserted as a temporary system message right before the latest
        # user turn, purely for this API call - self.history is untouched
        # beyond the user message above, so nothing tool-related ever
        # accumulates in permanent history and no duplicate system/user
        # messages are ever sent.
        request_messages = list(self.history)
        if tool_context:
            request_messages.insert(
                len(request_messages) - 1,
                {
                    "role": "system",
                    "content": (
                        "Real-time tool data for this turn (ground truth - "
                        "prioritize this over your own knowledge, and do not "
                        f"claim you lack real-time access): {tool_context}"
                    ),
                },
            )

        full_reply = ""
        pending = ""
        in_hidden = False
        hidden_tag: Optional[str] = None
        printed_prefix = False

        def _emit(chunk_text: str) -> None:
            nonlocal printed_prefix
            if not chunk_text:
                return
            if not printed_prefix:
                print("ULTRON: ", end="", flush=True)
                printed_prefix = True
            print(chunk_text, end="", flush=True)

        try:
            stream = self.client.chat(
                model=self.model,
                messages=request_messages,
                options={
                    "temperature": 0.2,
                    "num_predict": 120,
                },
                stream=True,
            )

            for chunk in stream:
                token = chunk.get("message", {}).get("content", "")
                if not token:
                    continue

                full_reply += token
                pending += token

                # Filter hidden reasoning tags out of the live display
                # while still accumulating the raw text for final cleanup.
                while True:
                    if in_hidden:
                        close_tag = f"</{hidden_tag}>"
                        idx = pending.find(close_tag)
                        if idx == -1:
                            break
                        pending = pending[idx + len(close_tag):]
                        in_hidden = False
                        hidden_tag = None
                        continue

                    lt_idx = pending.find("<")
                    if lt_idx == -1:
                        _emit(pending)
                        pending = ""
                        break

                    if lt_idx > 0:
                        _emit(pending[:lt_idx])
                        pending = pending[lt_idx:]

                    gt_idx = pending.find(">")
                    if gt_idx == -1:
                        break  # wait for the rest of the tag to arrive

                    tag_name = pending[1:gt_idx].strip().lower()
                    if tag_name in self._HIDDEN_TAGS:
                        in_hidden = True
                        hidden_tag = tag_name
                        pending = pending[gt_idx + 1:]
                        continue

                    _emit(pending[: gt_idx + 1])
                    pending = pending[gt_idx + 1:]
                    continue

            reply = self._strip_thinking(full_reply)
            if not reply:
                reply = "..."

            if not printed_prefix:
                print(f"ULTRON: {reply}")
            else:
                print()

            self.history.append({"role": "assistant", "content": reply})
            return reply
        except Exception as e:
            print(f"Ollama error: {e}")
            if self.history and self.history[-1]["role"] == "user":
                self.history.pop()
            fallback = "I'm having trouble reaching my reasoning engine right now."
            print(f"ULTRON: {fallback}")
            return fallback


# =========================================================
# SPEAKER (ULTRON CINEMATIC VOICE)
# =========================================================

class Speaker:
    """ULTRON cinematic voice: SAPI5 -> fast TTS -> low-freq body layer ->
    distortion -> metallic resonance -> dark echo -> low-latency playback.

    A fresh pyttsx3 engine is created for every utterance instead of reusing
    one long-lived engine. This is the standard fix for the pyttsx3 + SAPI5
    "growing delay" bug, where reusing one engine instance across many
    save_to_file()/runAndWait() calls causes each subsequent call to block
    for longer and longer (eventually 10-20+ seconds) because the SAPI5
    driver's internal event state does not fully reset between calls.
    Creating a new engine per call costs a small, constant ~0.05-0.2s of
    init overhead but eliminates the compounding delay entirely.
    """

    def __init__(self, rate: int = 215) -> None:
        self.rate = rate
        self.volume = 1.0

    def _make_engine(self) -> "pyttsx3.Engine":
        engine = pyttsx3.init("sapi5")
        engine.setProperty("rate", self.rate)
        engine.setProperty("volume", self.volume)
        return engine

    def speak(self, text: str) -> None:
        """Generates, processes, and PLAYS the ULTRON voice for `text`,
        fully blocking until playback has completely finished (including
        the echo/reverb tail) before returning. The caller (main loop) must
        not start listening again until this method returns."""
        if not text:
            return

        raw_wav: Optional[str] = None
        processed_wav: Optional[str] = None

        try:
            raw_fd = tempfile.NamedTemporaryFile(suffix="_raw.wav", delete=False)
            raw_wav = raw_fd.name
            raw_fd.close()

            processed_fd = tempfile.NamedTemporaryFile(suffix="_proc.wav", delete=False)
            processed_wav = processed_fd.name
            processed_fd.close()

            # ---------------------------------
            # 1. GENERATE FAST BASE VOICE
            # ---------------------------------
            tts_start = time.perf_counter()
            engine = self._make_engine()
            try:
                engine.save_to_file(text, raw_wav)
                engine.runAndWait()
            finally:
                try:
                    engine.stop()
                except Exception:
                    pass
            tts_time = time.perf_counter() - tts_start
            print(f"[Timing] TTS generation: {tts_time:.2f}s")

            # ---------------------------------
            # 2. LOAD AUDIO
            # ---------------------------------
            proc_start = time.perf_counter()

            if not os.path.exists(raw_wav) or os.path.getsize(raw_wav) == 0:
                print("TTS produced no audio file, skipping playback.")
                return

            sample_rate, audio = wavfile.read(raw_wav)

            if audio.size == 0:
                print("TTS produced empty audio, skipping playback.")
                return

            # Stereo -> mono
            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            audio = audio.astype(np.float32)

            # Normalize input
            max_value = np.max(np.abs(audio))
            if max_value > 0:
                audio /= max_value

            # ---------------------------------
            # 3. REMOVE EXCESSIVE SILENCE
            # ---------------------------------
            # Trailing pad is kept wide: quiet final consonants/phonemes
            # (e.g. a trailing "n" or soft stop) often dip under the
            # amplitude threshold before the word actually finishes, so
            # `active[-1]` can land slightly earlier than the real end of
            # speech. A wider trailing pad compensates for that without a
            # fragile, hand-tuned threshold - this is what prevents the
            # final syllables from being clipped off.
            threshold = 0.015
            LEADING_PAD_S = 0.03
            TRAILING_PAD_S = 0.35
            active = np.where(np.abs(audio) > threshold)[0]

            if len(active) > 0:
                start = max(0, active[0] - int(sample_rate * LEADING_PAD_S))
                end = min(len(audio), active[-1] + int(sample_rate * TRAILING_PAD_S))
                audio = audio[start:end]

            if audio.size == 0:
                print("TTS audio was silent, skipping playback.")
                return

            # ---------------------------------
            # 4. RESERVE ROOM FOR THE REVERB/ECHO TAIL
            # ---------------------------------
            # Zero-padding added BEFORE the echo/reverb effects are applied,
            # so the delayed echo taps (up to ~230ms later) have genuine
            # empty space to decay into instead of being squeezed inside
            # the boundaries of the original clip. This is what lets the
            # cinematic echo trail off naturally after the last word
            # instead of ending abruptly the instant speech stops.
            REVERB_TAIL_PAD_S = 0.25
            tail_pad_samples = int(sample_rate * REVERB_TAIL_PAD_S)
            audio = np.concatenate(
                [audio, np.zeros(tail_pad_samples, dtype=audio.dtype)]
            )

            # ---------------------------------
            # 5. PROPER PITCH/DOWNWARD TONE
            # ---------------------------------
            # We do NOT resample the whole file here - that would slow the
            # speech down. Instead we blend in a low-frequency body layer.
            low_sos = butter(2, 180, btype="lowpass", fs=sample_rate, output="sos")
            low_body = sosfilt(low_sos, audio)
            audio = audio * 0.78 + low_body * 0.38

            # ---------------------------------
            # 6. LOW-MID ULTRON BODY
            # ---------------------------------
            body_sos = butter(2, [120, 700], btype="bandpass", fs=sample_rate, output="sos")
            body = sosfilt(body_sos, audio)
            audio = audio + body * 0.28

            # ---------------------------------
            # 7. CONTROLLED ROBOTIC DISTORTION
            # ---------------------------------
            drive = 1.7
            audio = np.tanh(audio * drive)

            # ---------------------------------
            # 8. METALLIC RESONANCE
            # ---------------------------------
            t = np.arange(len(audio)) / sample_rate
            metallic_layer = (
                np.sin(2 * np.pi * 73 * t) * 0.035
                + np.sin(2 * np.pi * 146 * t) * 0.020
                + np.sin(2 * np.pi * 219 * t) * 0.010
            )
            audio = audio + audio * metallic_layer

            # ---------------------------------
            # 9. DARK MULTI-TAP ECHO
            # ---------------------------------
            # The tail-padding added in step 4 means these delayed taps
            # (75/145/230ms) now decay into real trailing silence instead
            # of being squeezed against the end of the array.
            echo_1 = int(sample_rate * 0.075)
            echo_2 = int(sample_rate * 0.145)
            echo_3 = int(sample_rate * 0.230)

            echo = np.zeros_like(audio)
            if echo_1 < len(audio):
                echo[echo_1:] += audio[:-echo_1] * 0.20
            if echo_2 < len(audio):
                echo[echo_2:] += audio[:-echo_2] * 0.11
            if echo_3 < len(audio):
                echo[echo_3:] += audio[:-echo_3] * 0.055

            audio = audio + echo

            # ---------------------------------
            # 10. FINAL SATURATION
            # ---------------------------------
            audio = np.tanh(audio * 1.15)

            # ---------------------------------
            # 11. FINAL NORMALIZATION
            # ---------------------------------
            max_value = np.max(np.abs(audio))
            if max_value > 0:
                audio /= max_value

            # Slight volume reduction to avoid harsh clipping.
            audio *= 0.88

            audio_int16 = (audio * 32767).astype(np.int16)

            # ---------------------------------
            # 12. SAVE PROCESSED WAV (kept for the PowerShell fallback path)
            # ---------------------------------
            wavfile.write(processed_wav, sample_rate, audio_int16)

            proc_time = time.perf_counter() - proc_start
            print(f"[Timing] Audio processing: {proc_time:.2f}s")

            # ---------------------------------
            # 13. PLAY PROCESSED AUDIO (fully blocking)
            # ---------------------------------
            self._play(processed_wav, sample_rate, audio_int16)

        except Exception as e:
            print(f"TTS processing error: {e}")

            # Fallback to plain, unprocessed voice so ULTRON still speaks.
            try:
                fallback_engine = self._make_engine()
                try:
                    fallback_engine.say(text)
                    fallback_engine.runAndWait()
                finally:
                    try:
                        fallback_engine.stop()
                    except Exception:
                        pass
            except Exception as fallback_error:
                print(f"TTS fallback error: {fallback_error}")

        finally:
            # ---------------------------------
            # 14. CLEANUP - always runs, and only AFTER playback (via _play,
            # which blocks on sd.wait()/PlaySync()) has fully completed.
            # ---------------------------------
            for path in (raw_wav, processed_wav):
                if path:
                    try:
                        if os.path.exists(path):
                            os.remove(path)
                    except OSError:
                        pass

    def _play(self, processed_wav: str, sample_rate: int, audio_int16: np.ndarray) -> None:
        """Plays the already-processed audio and BLOCKS until playback is
        fully finished, including the echo/reverb tail. sounddevice plays
        straight from the in-memory array (no extra process spawn, no
        re-reading the file from disk), which is both faster and simpler
        than shelling out to PowerShell for every single response. The
        PowerShell SoundPlayer call is kept only as a fallback, in case the
        PortAudio/WASAPI backend sounddevice relies on is unavailable.

        sd.play() + sd.wait() blocks until playback finishes - this is what
        guarantees the next microphone recording never starts early and the
        full response (including the last syllables and the reverb tail)
        is always heard."""
        print("[Timing] Playback started")
        try:
            sd.play(audio_int16, sample_rate)
            sd.wait()
        except Exception as e:
            print(f"sounddevice playback failed ({e}), falling back to PowerShell playback.")
            try:
                subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        f'(New-Object Media.SoundPlayer "{processed_wav}").PlaySync()',
                    ],
                    check=False,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            except Exception as e2:
                print(f"PowerShell playback also failed: {e2}")


# =========================================================
# MAIN LOOP
# =========================================================

def main() -> None:
    recorder = VoiceRecorder()
    recognizer = SpeechRecognizer()
    brain = UltronBrain()
    speaker = Speaker()
    tools = ToolProvider()

    try:
        recorder.start_stream()
    except Exception as e:
        print(f"Microphone error: {e}")
        return

    print("ULTRON VOICE ONLINE")

    try:
        while True:
            try:
                wav_path = recorder.listen_for_utterance()
            except Exception as e:
                print(f"Recording error: {e}")
                time.sleep(1)
                continue

            if not wav_path:
                continue

            print("Transcribing...")
            try:
                text = recognizer.transcribe(wav_path)
            except Exception as e:
                print(f"Whisper error: {e}")
                text = ""
            finally:
                try:
                    os.remove(wav_path)
                except OSError:
                    pass

            if not text:
                continue

            print(f"You: {text}")

            # --- Real-time tool detection (time / date / weather) ---
            # This context is generated fresh every turn and handed to
            # UltronBrain.ask() as a request-only parameter - it is never
            # stored in conversation history.
            try:
                intent = tools.detect_intent(text)
                tool_context = tools.get_tool_context(intent) if intent else None
            except Exception as e:
                print(f"Tool detection error: {e}")
                tool_context = None

            ollama_start = time.perf_counter()
            try:
                reply = brain.ask(text, tool_context=tool_context)
            except Exception as e:
                print(f"Ollama error: {e}")
                reply = "I'm having trouble reaching my reasoning engine right now."
            ollama_time = time.perf_counter() - ollama_start
            print(f"[Timing] Ollama: {ollama_time:.2f}s")

            # speaker.speak() fully blocks until playback (including the
            # reverb tail) has completed before returning, so the loop
            # only goes back to "Listening..." once ULTRON has finished
            # speaking.
            speaker.speak(reply)

    except KeyboardInterrupt:
        print("\nShutting down ULTRON...")
    except Exception as e:
        print(f"Fatal error: {e}")
    finally:
        recorder.stop_stream()


if __name__ == "__main__":
    main()