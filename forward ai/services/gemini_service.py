
import os
import json

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")

if not GEMINI_API_KEY:
    raise ValueError("Gemini API key is missing!")

if not GEMINI_MODEL:
    raise ValueError("Gemini model name is missing!")

client = genai.Client(api_key=GEMINI_API_KEY)


# Expected structure of Gemini's response
AI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "market_sentiment": {
            "type": "STRING",
            "enum": ["Positive", "Negative", "Neutral"]
        },
        "momentum": {
            "type": "STRING",
            "enum": ["Strong", "Moderate", "Weak", "Unknown"]
        },
        "risk_level": {
            "type": "STRING",
            "enum": ["Low", "Moderate", "High", "Unknown"]
        },
        "market_summary": {
            "type": "STRING"
        },
        "observation": {
            "type": "STRING"
        },
        "confidence": {
            "type": "STRING",
            "enum": ["Low", "Medium", "High"]
        }
    },
    "required": [
        "market_sentiment",
        "momentum",
        "risk_level",
        "market_summary",
        "observation",
        "confidence"
    ]
}


def analyze_crypto(coin):

    prompt = f"""
    You are a cryptocurrency market data analyst.

    Analyze the following cryptocurrency snapshot.

    DATA:
    {json.dumps(coin, indent=2)}

    Instructions:

    1. Analyze only the supplied numerical market data.
    2. Identify the market sentiment.
    3. Describe the price momentum.
    4. Give a cautious qualitative risk assessment.
    5. Write a short market summary.
    6. Provide one observation based on the data.
    7. Do not invent prices, statistics or events.
    8. If data is insufficient, explicitly mention
       that in your observation and use Unknown where appropriate.
    9. Do not provide buy/sell recommendations.
    10. Do not treat this snapshot as proof of future performance.

    Return only JSON matching the requested schema.
    """

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=AI_RESPONSE_SCHEMA,
            temperature=0.2,
            max_output_tokens=500
        )
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response")

    ai_data = json.loads(response.text)

    return ai_data


def enrich_crypto_data(processed_records):

    enriched_records = []

    for coin in processed_records:

        print(
            f"\nAnalyzing {coin['coin_name']} using Gemini..."
        )

        try:

            ai_analysis = analyze_crypto(coin)

            # Combine original JSON and AI-generated JSON
            enriched_coin = {
                **coin,
                "ai_analysis": ai_analysis
            }

            enriched_records.append(enriched_coin)

            print(
                f"Gemini analysis completed for {coin['coin_name']}"
            )

        except Exception as error:

            print(
                f"Gemini error for {coin['coin_name']}: {error}"
            )

            # Preserve original processed data
            # even if Gemini fails
            enriched_coin = {
                **coin,
                "ai_analysis": None,
                "ai_error": str(error)
            }

            enriched_records.append(enriched_coin)

    return enriched_records
