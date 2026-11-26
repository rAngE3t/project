import yfinance as yf
import pandas as pd
import numpy as np

from langchain_core.tools import tool


@tool
def technical_analysis(ticker: str) -> dict:
    """
    Calculate basic technical indicators for a stock.
    """

    data = yf.download(
        ticker,
        period="6mo",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        return {"error": "No market data found"}

    close = data["Close"]

    # Handle yfinance multi-index columns
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    sma_20 = close.rolling(20).mean().iloc[-1]
    sma_50 = close.rolling(50).mean().iloc[-1]

    # RSI
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    current_price = close.iloc[-1]

    return {
        "ticker": ticker.upper(),
        "current_price": round(float(current_price), 2),
        "sma_20": round(float(sma_20), 2),
        "sma_50": round(float(sma_50), 2),
        "rsi_14": round(float(rsi.iloc[-1]), 2),
        "above_sma_20": bool(current_price > sma_20),
        "above_sma_50": bool(current_price > sma_50),
    }