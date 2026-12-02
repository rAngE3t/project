from app.services.llm import get_llm
from app.tools.financial_tools import get_company_financials


def run_financial_agent(ticker: str):

    llm = get_llm()

    prompt = f"""
You are a Financial Analysis Agent.

Analyze the company represented by ticker:

{ticker}

Use the available financial tool.

Focus on:

- Revenue growth
- Profitability
- Valuation
- Debt
- ROE
- EPS
- Market capitalization

Do not give personalized investment advice.

Return a concise structured analysis.
"""

    response = llm.bind_tools(
        [get_company_financials]
    ).invoke(prompt)

    if response.tool_calls:
        tool_call = response.tool_calls[0]

        result = get_company_financials.invoke(
            tool_call["args"]
        )

        final = llm.invoke(
            f"""
Analyze these financial metrics for {ticker}:

{result}

Give:
1. Financial health
2. Strengths
3. Weaknesses
4. Important risks
"""
        )

        return {
            "data": result,
            "analysis": final.content
        }

    return {
        "analysis": response.content
    }