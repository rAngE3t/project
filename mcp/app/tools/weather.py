import requests


CITY_COORDINATES = {
    "dubai": (25.2048, 55.2708),
    "abu dhabi": (24.4539, 54.3773),
    "singapore": (1.3521, 103.8198),
    "bangkok": (13.7563, 100.5018),
    "london": (51.5074, -0.1278),
}


def get_weather(city: str):

    city_key = city.lower().strip()

    if city_key not in CITY_COORDINATES:
        return {
            "error": f"Coordinates not available for {city}"
        }

    latitude, longitude = CITY_COORDINATES[city_key]

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,weather_code",
        "timezone": "auto"
    }

    response = requests.get(
        url,
        params=params,
        timeout=10
    )

    response.raise_for_status()

    data = response.json()

    return {
        "city": city,
        "temperature": data["current"]["temperature_2m"],
        "weather_code": data["current"]["weather_code"],
        "timezone": data["timezone"]
    }