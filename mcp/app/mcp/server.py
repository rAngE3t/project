from fastmcp import FastMCP
import requests

mcp = FastMCP("Travel Assistant")


@mcp.tool()
def get_weather(
    latitude: float,
    longitude: float
):

    """Get current weather for a location."""

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m",
    }

    response = requests.get(
        url,
        params=params
    )

    return response.json()



from tools.weather import get_weather
from tools.currency import get_currency
from tools.flights import search_flights
from tools.hotels import search_hotels


mcp = FastMCP("Visa Travel Assistant")


@mcp.tool()
def currency(base: str, target: str):
    """
    Get current currency exchange rate.
    """
    return get_currency(base, target)





if __name__ == "__main__":
    mcp.run()