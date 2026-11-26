from app.services.llm import get_llm
from app.tools.technical_tools import technical_analysis


def run_technical_agent(ticker: str):

    llm = get_llm()

    prompt = f"""
You are a Technical Analysis Agent.

Analyze:

{ticker}

Use the technical analysis tool.

Evaluate:

- Current price
- SMA 20
- SMA 50
- RSI
- Trend
- Momentum

Do not provide personalized investment advice.
"""

    response = llm.bind_tools(
        [technical_analysis]
    ).invoke(prompt)

    if response.tool_calls:

        tool_call = response.tool_calls[0]

        result = technical_analysis.invoke(
            tool_call["args"]
        )

        final = llm.invoke(
            f"""
Analyze these technical indicators:

{result}

Return:

Trend:
Momentum:
Technical strengths:
Technical weaknesses:
Risk observations:
"""
        )

        return {
            "data": result,
            "analysis": final.content
        }

    return {
        "analysis": response.content
    }