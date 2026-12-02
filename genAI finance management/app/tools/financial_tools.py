import yfinance as yf
from langchain_core.tools import tool


@tool
def get_company_financials(ticker: str) -> dict:
    """
    Get basic financial information for a publicly traded company.
    Input should be a stock ticker such as AAPL, NVDA, MSFT.
    """

    stock = yf.Ticker(ticker)

    info = stock.info

    return {
        "company": info.get("longName"),
        "ticker": ticker.upper(),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "market_cap": info.get("marketCap"),
        "current_price": info.get("currentPrice"),
        "pe_ratio": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "profit_margin": info.get("profitMargins"),
        "revenue_growth": info.get("revenueGrowth"),
        "return_on_equity": info.get("returnOnEquity"),
        "debt_to_equity": info.get("debtToEquity"),
        "eps": info.get("trailingEps"),
    }