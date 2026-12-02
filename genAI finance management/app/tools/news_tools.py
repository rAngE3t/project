import feedparser

from langchain_core.tools import tool


@tool
def get_company_news(company: str) -> list:
    """
    Retrieve recent news headlines for a company.
    """

    query = company.replace(" ", "+") + "+stock"

    url = (
        "https://news.google.com/rss/search?"
        f"q={query}&hl=en-US&gl=US&ceid=US:en"
    )

    feed = feedparser.parse(url)

    results = []

    for entry in feed.entries[:10]:
        results.append({
            "title": entry.get("title"),
            "link": entry.get("link"),
            "published": entry.get("published")
        })

    return results