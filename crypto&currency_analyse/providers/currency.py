import requests
from datetime import date, timedelta


def get_fx_history(
    base="USD",
    target="EUR",
    days=30
):

    end_date = date.today()
    start_date = end_date - timedelta(days=days)

    url = (
        f"https://api.frankfurter.dev/v1/"
        f"{start_date}..{end_date}"
    )

    response = requests.get(
        url,
        params={
            "base": base,
            "symbols": target
        },
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    history = []

    for date_str, rates in sorted(
        data["rates"].items()
    ):
        if target in rates:

            history.append([
                date_str,
                rates[target]
            ])

    return history