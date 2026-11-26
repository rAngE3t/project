from app.agents.financial_agent import run_financial_agent
from app.agents.technical_agent import run_technical_agent
from app.agents.sentiment_agent import run_sentiment_agent
from app.agents.risk_agent import run_risk_agent
from app.agents.report_agent import generate_report


def run_financial_analysis(ticker: str):

    ticker = ticker.upper().strip()

    # Agent 1
    financial = run_financial_agent(ticker)

    # Agent 2
    technical = run_technical_agent(ticker)

    # Agent 3
    sentiment = run_sentiment_agent(ticker)

    # Agent 4
    risk = run_risk_agent(
        financial_analysis=financial,
        technical_analysis=technical,
        sentiment_analysis=sentiment
    )

    # Agent 5
    report = generate_report(
        ticker=ticker,
        financial=financial,
        technical=technical,
        sentiment=sentiment,
        risk=risk
    )

    return {
        "ticker": ticker,
        "financial": financial,
        "technical": technical,
        "sentiment": sentiment,
        "risk": risk,
        "report": report
    }