import pandas as pd


def analyze_series(data):

    if not data:
        raise ValueError("No market data available")

    df = pd.DataFrame(
        data,
        columns=["timestamp", "price"]
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df["price"] = pd.to_numeric(
        df["price"],
        errors="coerce"
    )

    df = df.dropna()

    df = df.sort_values("timestamp")

    if len(df) < 2:
        raise ValueError(
            "Not enough data for analysis"
        )

    # Daily percentage returns
    returns = df["price"].pct_change().dropna()

    start = float(df["price"].iloc[0])
    current = float(df["price"].iloc[-1])

    percentage_change = (
        (current / start) - 1
    ) * 100

    volatility = returns.std() * 100

    sma_7 = df["price"].tail(7).mean()

    highest = df["price"].max()
    lowest = df["price"].min()

    # Simple trend calculation
    if current > sma_7:
        trend = "Bullish"
    elif current < sma_7:
        trend = "Bearish"
    else:
        trend = "Neutral"

    return {
        "start": round(start, 4),

        "current": round(current, 4),

        "change_pct": round(
            percentage_change,
            2
        ),

        "high": round(
            float(highest),
            4
        ),

        "low": round(
            float(lowest),
            4
        ),

        "volatility_pct": round(
            float(volatility),
            2
        ),

        "sma_7": round(
            float(sma_7),
            4
        ),

        "trend": trend,

        "data_points": len(df)
    }


def prepare_chart_data(data):

    chart = []

    for timestamp, price in data:

        chart.append({
            "date": str(timestamp),
            "value": float(price)
        })

    return chart