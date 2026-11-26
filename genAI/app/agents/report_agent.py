from app.services.llm import get_llm


def generate_report(
    ticker,
    financial,
    technical,
    sentiment,
    risk
):

    llm = get_llm()

    prompt = f"""
You are the final Financial Research Report Agent.

Create a professional research-style report for:

{ticker}

FINANCIAL ANALYSIS:
{financial}

TECHNICAL ANALYSIS:
{technical}

NEWS/SENTIMENT:
{sentiment}

RISK ANALYSIS:
{risk}

Create:

# Executive Summary

# Financial Health

# Technical Analysis

# News Sentiment

# Risk Analysis

# Key Findings

# Important Caveats

Do not provide personalized investment advice.
Clearly distinguish factual data from interpretation.
"""

    response = llm.invoke(prompt)

    return response.content