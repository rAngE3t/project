import requests


def get_crypto_history(
    coin_id="bitcoin",
    days=30,
    vs_currency="usd"
):

    url = (
        f"https://api.coingecko.com/api/v3/"
        f"coins/{coin_id}/market_chart"
    )

    response = requests.get(
        url,
        params={
            "vs_currency": vs_currency,
            "days": days
        },
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    return data["prices"]