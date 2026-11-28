
from datetime import datetime, timezone


def validate_crypto_data(coin):
    """
    Validate incoming cryptocurrency data.
    """

    required_fields = [
        "id",
        "symbol",
        "name",
        "current_price",
        "market_cap",
        "total_volume"
    ]

    for field in required_fields:
        if field not in coin or coin[field] is None:
            raise ValueError(
                f"Missing required field: {field}"
            )

    if not isinstance(coin["current_price"], (int, float)):
        raise ValueError("Invalid cryptocurrency price")

    if coin["current_price"] < 0:
        raise ValueError("Price cannot be negative")

    return True


def process_crypto_data(raw_data):

    processed_records = []

    for coin in raw_data:

        try:

            validate_crypto_data(coin)

            price = coin["current_price"]

            price_change = coin.get(
                "price_change_percentage_24h"
            )

            high_price = coin.get("high_24h")
            low_price = coin.get("low_24h")

            # Calculate price movement
            if price_change is None:
                market_trend = "Unknown"

            elif price_change > 0:
                market_trend = "Bullish"

            elif price_change < 0:
                market_trend = "Bearish"

            else:
                market_trend = "Neutral"

            # Calculate price range
            if high_price is not None and low_price is not None:
                price_range = high_price - low_price
            else:
                price_range = None

            # Create transformed JSON
            processed_coin = {

                "coin_id": coin["id"],

                "coin_name": coin["name"],

                "symbol": coin["symbol"].upper(),

                "price_usd": price,

                "market_cap_usd": coin["market_cap"],

                "volume_24h_usd": coin["total_volume"],

                "price_change_24h": price_change,

                "market_trend": market_trend,

                "high_24h": high_price,

                "low_24h": low_price,

                "price_range_24h": price_range,

                "source": "CoinGecko",

                "processed": True,

                "processed_at": datetime.now(
                    timezone.utc
                ).isoformat()

            }

            processed_records.append(processed_coin)

        except (ValueError, TypeError) as error:

            print(
                f"Skipping {coin.get('id', 'unknown')}: {error}"
            )

    return processed_records
