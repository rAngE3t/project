from app.services.llm import get_llm
from app.tools.news_tools import get_company_news


def run_sentiment_agent(company: str):

    llm = get_llm()

    news = get_company_news.invoke({
        "company": company
    })

    if not news:
        return {
            "news": [],
            "analysis": "No recent news found."
        }

    response = llm.invoke(
        f"""
You are a financial news sentiment analyst.

Analyze these recent headlines:

{news}

Classify the overall sentiment as:

Positive
Neutral
Negative

Then explain:

1. Overall sentiment
2. Major positive signals
3. Major negative signals
4. Important themes
5. Potential risks

Do not provide personalized investment advice.
"""
    )

    return {
        "news": news,
        "analysis": response.content
    }