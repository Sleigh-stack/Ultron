"""Intent detection, weather formatting and the realtime context builder."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping

import pytest

from ultron.config import Location
from ultron.tools import weather
from ultron.tools.realtime import WEATHER_UNAVAILABLE, Intent, IntentDetector, RealtimeTools

FORECAST: dict[str, Any] = {
    "current": {
        "temperature_2m": 27.4,
        "relative_humidity_2m": 61,
        "weather_code": 2,
    },
    "daily": {
        "time": ["2026-12-08", "2026-12-09", "2026-12-10"],
        "weather_code": [2, 61, 0],
        "temperature_2m_max": [29.1, 27.0, 30.2],
        "temperature_2m_min": [18.4, 19.0, 20.1],
        "precipitation_probability_max": [10, 80, 5],
    },
}


@pytest.fixture
def fixed_now() -> datetime:
    return datetime(2026, 12, 8, 9, 5)


@pytest.fixture
def tools(fixed_now) -> RealtimeTools:
    return RealtimeTools(
        location=Location(label="Testville"),
        fetcher=lambda _url: FORECAST,
        now=lambda: fixed_now,
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("what time is it", Intent.TIME),
        ("tell me the time", Intent.TIME),
        ("what's the date today", Intent.DATE),
        ("what day is it", Intent.DATE),
        ("is it going to rain", Intent.WEATHER_CURRENT),
        ("what's the weather today", Intent.WEATHER_TODAY),
        ("weather tomorrow", Intent.WEATHER_TOMORROW),
        ("what's the forecast for the weekend", Intent.WEATHER_FORECAST),
        ("play some music", None),
        ("", None),
    ],
)
def test_intent_detection(text, expected):
    assert IntentDetector().detect(text) == expected


def test_time_and_date_are_formatted_for_speech(tools):
    assert tools.current_time() == "9:05 AM"
    assert tools.current_date() == "Tuesday, 08 December 2026"


def test_context_for_time_and_date(tools):
    assert tools.context_for(Intent.TIME).startswith("The current local time in Testville is 9:05 AM")
    assert "Tuesday, 08 December 2026" in tools.context_for(Intent.DATE)


def test_weather_context_uses_current_conditions(tools):
    sentence = tools.context_for(Intent.WEATHER_CURRENT)
    assert "partly cloudy" in sentence
    assert "27.4°C" in sentence
    assert "61%" in sentence


def test_weather_context_for_today_and_tomorrow(tools):
    assert "today" in tools.context_for(Intent.WEATHER_TODAY)
    assert "slight rain" in tools.context_for(Intent.WEATHER_TOMORROW)
    assert "tomorrow" in tools.context_for(Intent.WEATHER_TOMORROW)


def test_weather_context_for_multi_day_forecast(tools):
    sentence = tools.context_for(Intent.WEATHER_FORECAST)
    assert "Upcoming Testville forecast" in sentence
    assert sentence.count("2026-12-") == 3


def test_weather_is_cached_between_calls(fixed_now):
    calls: list[str] = []

    def fetcher(url: str) -> Mapping[str, Any]:
        calls.append(url)
        return FORECAST

    tools = RealtimeTools(location=Location(label="Testville"), fetcher=fetcher, now=lambda: fixed_now)
    tools.describe_weather(Intent.WEATHER_CURRENT)
    tools.describe_weather(Intent.WEATHER_TODAY)
    assert len(calls) == 1


def test_weather_failure_is_reported_honestly():
    tools = RealtimeTools(fetcher=lambda _url: None, now=lambda: datetime(2026, 1, 1))
    assert tools.context_for(Intent.WEATHER_CURRENT) == WEATHER_UNAVAILABLE


def test_unknown_intent_has_no_context(tools):
    assert tools.context_for(None) is None
    assert tools.context_for("something-else") is None


def test_build_url_encodes_the_timezone():
    url = RealtimeTools(location=Location(tz_name="Asia/Kolkata")).build_url()
    # A slash is legal in a query string, so quote() leaves it alone.
    assert "timezone=Asia/Kolkata" in url
    assert "forecast_days=3" in url


def test_weather_code_descriptions():
    assert weather.describe_weather_code(0) == "clear sky"
    assert weather.describe_weather_code(None) == "unknown conditions"
    assert weather.describe_weather_code(1234) == "unknown conditions"
    assert weather.describe_weather_code("bad") == "unknown conditions"


def test_format_daily_handles_short_payloads():
    assert weather.format_daily({}, "Testville", 0, "today") == (
        "Forecast data for that day is currently unavailable."
    )
    assert weather.format_forecast({}, "Testville") == "Forecast data is currently unavailable."
