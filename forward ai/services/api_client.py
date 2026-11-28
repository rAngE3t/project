
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("COINGECKO_API_KEY")

BASE_URL = "https://api.coingecko.com/api/v3"


def fetch_crypto_data():

    if not API_KEY:
        raise ValueError("CoinGecko API key is missing!")

    endpoint = f"{BASE_URL}/coins/markets"

    headers = {
        "x-cg-demo-api-key": API_KEY
    }

    params = {
        "vs_currency": "usd",
        "ids": "bitcoin,ethereum,solana,dogecoin",
        "order": "market_cap_desc",
        "per_page": 4,
        "page": 1
    }

    response = requests.get(
        endpoint,
        headers=headers,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    if not isinstance(data, list):
        raise ValueError("Unexpected API response format")

    return data
