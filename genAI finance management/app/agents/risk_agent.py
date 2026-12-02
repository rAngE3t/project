from app.services.llm import get_llm


def run_risk_agent(
    financial_analysis,
    technical_analysis,
    sentiment_analysis
):

    llm = get_llm()

    prompt = f"""
You are a Financial Risk Analysis Agent.

Review the following analyses.

FINANCIAL:
{financial_analysis}

TECHNICAL:
{technical_analysis}

SENTIMENT:
{sentiment_analysis}

Identify:

1. Financial risks
2. Market risks
3. Valuation risks
4. Sentiment risks
5. Overall risk level

Use:
LOW
MEDIUM
HIGH

Do not provide personalized investment advice.
"""

    response = llm.invoke(prompt)

    return response.content