"""Realtime facts for a single turn: time, date and weather.

Two separable pieces:

* :class:`IntentDetector` — pure keyword classification, no I/O.
* :class:`RealtimeTools` — fetches weather with a short cache and formats the
  answer. The HTTP call is injectable so tests never touch the network.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any, Callable, Mapping, Optional

try:  # pragma: no cover - Python 3.9+ always has zoneinfo
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]

from ..config import Location
from ..errors import ToolError
from ..logging_setup import get_logger
from . import weather

logger = get_logger(__name__)

__all__ = [
    "Intent",
    "IntentDetector",
    "RealtimeTools",
    "WEATHER_UNAVAILABLE",
]

WeatherFetcher = Callable[[str], Optional[Mapping[str, Any]]]

WEATHER_UNAVAILABLE = "Weather data is currently unavailable due to a network or API issue."


class Intent:
    """Realtime intents, expressed as plain strings for easy logging."""

    TIME = "time"
    DATE = "date"
    WEATHER_CURRENT = "weather_current"
    WEATHER_TODAY = "weather_today"
    WEATHER_TOMORROW = "weather_tomorrow"
    WEATHER_FORECAST = "weather_forecast"


class IntentDetector:
    """Classify a transcript as a time, date or weather question."""

    TIME_KEYWORDS = (
        "what time",
        "current time",
        "time is it",
        "tell me the time",
        "what's the time",
        "whats the time",
    )
    DATE_KEYWORDS = (
        "what date",
        "today's date",
        "todays date",
        "what day",
        "current date",
        "what's the date",
        "whats the date",
        "tell me the date",
        "day is it",
    )
    WEATHER_KEYWORDS = (
        "weather",
        "rain",
        "raining",
        "rainy",
        "temperature",
        "forecast",
        "hot outside",
        "cold outside",
        "sunny",
        "cloudy",
        "humidity",
        "how hot",
        "how cold",
        "umbrella",
    )
    FORECAST_KEYWORDS = ("weekend", "upcoming", "next few days", "this week")

    def detect(self, text: str) -> Optional[str]:
        lowered = (text or "").lower().strip()
        if not lowered:
            return None

        if any(keyword in lowered for keyword in self.TIME_KEYWORDS):
            return Intent.TIME
        if any(keyword in lowered for keyword in self.DATE_KEYWORDS):
            return Intent.DATE
        if any(keyword in lowered for keyword in self.WEATHER_KEYWORDS):
            if "tomorrow" in lowered:
                return Intent.WEATHER_TOMORROW
            if any(keyword in lowered for keyword in self.FORECAST_KEYWORDS):
                return Intent.WEATHER_FORECAST
            if "today" in lowered:
                return Intent.WEATHER_TODAY
            return Intent.WEATHER_CURRENT
        return None


class RealtimeTools:
    """Produce a short factual context string for one request."""

    CACHE_TTL_S = 600

    def __init__(
        self,
        location: Optional[Location] = None,
        detector: Optional[IntentDetector] = None,
        fetcher: Optional[WeatherFetcher] = None,
        now: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.location = location or Location()
        self.detector = detector or IntentDetector()
        self._tz = self._load_timezone(self.location.tz_name)
        self._now = now or self._system_now
        self._fetch = fetcher or self._fetch_from_open_meteo
        self._cache: Optional[Mapping[str, Any]] = None
        self._cache_time = 0.0

    # ------------------------------------------------------------------ time

    @staticmethod
    def _load_timezone(name: str):
        """Resolve a timezone, tolerating systems without a tz database.

        Windows ships no IANA database; ``tzdata`` provides it. Rather than crash
        the whole tool layer, fall back to system local time and say so.
        """
        if ZoneInfo is None:  # pragma: no cover - Python < 3.9
            return None
        try:
            return ZoneInfo(name)
        except Exception:
            logger.warning(
                "timezone %r is unavailable (install 'tzdata'); using system local time",
                name,
            )
            return None

    def _system_now(self) -> datetime:
        return datetime.now(self._tz) if self._tz is not None else datetime.now()

    def current_time(self) -> str:
        formatted = self._now().strftime("%I:%M %p").lstrip("0")
        return formatted or self._now().strftime("%I:%M %p")

    def current_date(self) -> str:
        return self._now().strftime("%A, %d %B %Y")

    # --------------------------------------------------------------- weather

    def build_url(self) -> str:
        return (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={self.location.latitude}&longitude={self.location.longitude}"
            "&current=temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m"
            "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"
            f"&timezone={urllib.parse.quote(self.location.tz_name)}"
            "&forecast_days=3"
        )

    def _fetch_from_open_meteo(self, url: str) -> Optional[Mapping[str, Any]]:
        try:
            with urllib.request.urlopen(url, timeout=4) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.warning("weather request failed: %s", exc)
            return None

    def weather_data(self, *, force: bool = False) -> Optional[Mapping[str, Any]]:
        now = time.monotonic()
        if not force and self._cache is not None and (now - self._cache_time) < self.CACHE_TTL_S:
            return self._cache

        data = self._fetch(self.build_url())
        if data is not None:
            self._cache = data
            self._cache_time = now
        return data

    def describe_weather(self, intent: str) -> str:
        data = self.weather_data()
        if not data:
            return WEATHER_UNAVAILABLE
        label = self.location.label

        if intent == Intent.WEATHER_CURRENT:
            return weather.format_current(data, label)
        if intent == Intent.WEATHER_TODAY:
            return weather.format_daily(data, label, 0, "today")
        if intent == Intent.WEATHER_TOMORROW:
            return weather.format_daily(data, label, 1, "tomorrow")
        return weather.format_forecast(data, label)

    # --------------------------------------------------------------- context

    def detect(self, text: str) -> Optional[str]:
        return self.detector.detect(text)

    def context_for(self, intent: Optional[str]) -> Optional[str]:
        """Factual sentence for this request only. Never stored in history."""
        try:
            if intent == Intent.TIME:
                return f"The current local time in {self.location.label} is {self.current_time()}."
            if intent == Intent.DATE:
                return f"Today's date in {self.location.label} is {self.current_date()}."
            if intent and intent.startswith("weather"):
                return self.describe_weather(intent)
            return None
        except ToolError:  # pragma: no cover - defensive
            raise
        except Exception as exc:
            logger.warning("tool context failed: %s", exc)
            return None
