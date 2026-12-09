import json
import logging
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from app.services.http_client import urlopen_with_retry

logger = logging.getLogger(__name__)

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "thunderstorm with heavy hail",
}


def _get_json(url: str, params: dict[str, str]) -> dict:
    request_url = f"{url}?{urlencode(params)}"
    try:
        logger.info("Starting Open-Meteo request to %s", url)
        with urlopen_with_retry(
            urlopen,
            request_url,
            timeout=15,
            service="Open-Meteo",
            logger=logger,
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(
            f"Open-Meteo request failed with HTTP {exc.code}."
        ) from exc
    except URLError as exc:
        raise RuntimeError(
            "Could not connect to the Open-Meteo weather service."
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Open-Meteo returned an invalid response.") from exc

    if not isinstance(payload, dict):
        raise TypeError("Open-Meteo returned an invalid response.")
    logger.info("Open-Meteo request completed to %s", url)
    return payload


def get_weather_impl(location: str) -> str:
    location = location.strip()
    if not location:
        raise ValueError("Provide a city or location to get a weather forecast.")

    geocoding = _get_json(
        GEOCODING_URL,
        {"name": location, "count": "1", "language": "en", "format": "json"},
    )
    results = geocoding.get("results") or []
    if not results:
        return f"No matching location was found for '{location}'."
    place = results[0]
    latitude = place.get("latitude")
    longitude = place.get("longitude")
    if latitude is None or longitude is None:
        raise RuntimeError("Open-Meteo did not return coordinates for the location.")

    forecast = _get_json(
        FORECAST_URL,
        {
            "latitude": str(latitude),
            "longitude": str(longitude),
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "precipitation,weather_code,wind_speed_10m"
            ),
            "daily": (
                "temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max"
            ),
            "forecast_days": "1",
            "timezone": "auto",
        },
    )
    current = forecast.get("current", {})
    daily = forecast.get("daily", {})
    weather_code = current.get("weather_code")
    condition = WEATHER_CODES.get(weather_code, f"weather code {weather_code}")
    name = ", ".join(
        part for part in (place.get("name"), place.get("admin1"), place.get("country"))
        if part
    )

    def first_value(values: dict, key: str) -> str:
        value = values.get(key)
        return str(value[0]) if isinstance(value, list) and value else "unavailable"

    return (
        f"Weather for {name}: {condition}; "
        f"{current.get('temperature_2m', 'unavailable')}°C currently "
        f"(feels like {current.get('apparent_temperature', 'unavailable')}°C), "
        f"humidity {current.get('relative_humidity_2m', 'unavailable')}%, "
        f"wind {current.get('wind_speed_10m', 'unavailable')} km/h. "
        f"Today's high/low: {first_value(daily, 'temperature_2m_max')}°C/"
        f"{first_value(daily, 'temperature_2m_min')}°C; "
        f"precipitation probability: "
        f"{first_value(daily, 'precipitation_probability_max')}%. "
        "Source: Open-Meteo."
    )
