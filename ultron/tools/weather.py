"""Weather code mapping and Open-Meteo response formatting.

The formatting functions are pure: they take the decoded JSON payload and return
a spoken sentence. That keeps the network layer replaceable and the wording
testable.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

__all__ = ["WMO_CODES", "describe_weather_code", "format_current", "format_daily", "format_forecast"]

WMO_CODES: dict[int, str] = {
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


def describe_weather_code(code: Optional[int]) -> str:
    """Human description for a WMO weather code."""
    if code is None:
        return "unknown conditions"
    try:
        return WMO_CODES.get(int(code), "unknown conditions")
    except (TypeError, ValueError):
        return "unknown conditions"


def _value(mapping: Mapping[str, Any], key: str, index: int) -> Any:
    series = mapping.get(key) or []
    if index < len(series):
        return series[index]
    return None


def format_current(data: Mapping[str, Any], label: str) -> str:
    """Speak the current conditions."""
    current = data.get("current") or {}
    parts = [f"Current weather in {label}: {describe_weather_code(current.get('weather_code'))}"]

    temperature = current.get("temperature_2m")
    if temperature is not None:
        parts.append(f"temperature {temperature}°C")
    humidity = current.get("relative_humidity_2m")
    if humidity is not None:
        parts.append(f"humidity {humidity}%")
    return ", ".join(parts) + "."


def format_daily(data: Mapping[str, Any], label: str, index: int, day_label: str) -> str:
    """Speak one day from the daily forecast."""
    daily = data.get("daily") or {}
    dates = daily.get("time") or []
    if index >= len(dates):
        return "Forecast data for that day is currently unavailable."

    parts = [
        f"Forecast for {day_label} in {label}: "
        f"{describe_weather_code(_value(daily, 'weather_code', index))}"
    ]
    high = _value(daily, "temperature_2m_max", index)
    low = _value(daily, "temperature_2m_min", index)
    if high is not None and low is not None:
        parts.append(f"high {high}°C, low {low}°C")
    rain = _value(daily, "precipitation_probability_max", index)
    if rain is not None:
        parts.append(f"chance of rain {rain}%")
    return ", ".join(parts) + "."


def format_forecast(data: Mapping[str, Any], label: str, days: int = 3) -> str:
    """Speak a short multi-day outlook."""
    daily = data.get("daily") or {}
    dates = daily.get("time") or []
    if not dates:
        return "Forecast data is currently unavailable."

    lines = []
    for index in range(min(days, len(dates))):
        description = describe_weather_code(_value(daily, "weather_code", index))
        high = _value(daily, "temperature_2m_max", index)
        low = _value(daily, "temperature_2m_min", index)
        lines.append(f"{dates[index]}: {description}, high {high}°C, low {low}°C")
    return f"Upcoming {label} forecast - " + "; ".join(lines) + "."
