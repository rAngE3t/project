import requests


def get_currency(base: str, target: str):

    url = f"https://api.frankfurter.app/latest"

    params = {
        "from": base.upper(),
        "to": target.upper()
    }

    response = requests.get(
        url,
        params=params,
        timeout=10
    )

    response.raise_for_status()

    data = response.json()

    return {
        "base": base.upper(),
        "target": target.upper(),
        "rate": data["rates"].get(target.upper())
    }