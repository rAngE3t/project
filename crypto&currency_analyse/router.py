import os
import re
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Common currencies
CURRENCIES = {
    "usd": "USD",
    "dollar": "USD",
    "us dollar": "USD",

    "eur": "EUR",
    "euro": "EUR",

    "gbp": "GBP",
    "pound": "GBP",
    "british pound": "GBP",

    "inr": "INR",
    "rupee": "INR",
    "indian rupee": "INR",

    "jpy": "JPY",
    "yen": "JPY",
    "japanese yen": "JPY",

    "aud": "AUD",
    "australian dollar": "AUD",

    "cad": "CAD",
    "canadian dollar": "CAD",

    "chf": "CHF",
    "swiss franc": "CHF",

    "cny": "CNY",
    "yuan": "CNY",
    "chinese yuan": "CNY",

    "sgd": "SGD",
    "sg dollar": "SGD",

    "aed": "AED",
    "dirham": "AED",

    "sar": "SAR",
    "saudi riyal": "SAR"
}

CRYPTO = {
    "bitcoin": "bitcoin",
    "btc": "bitcoin",

    "ethereum": "ethereum",
    "eth": "ethereum",

    "solana": "solana",
    "sol": "solana",

    "cardano": "cardano",
    "ada": "cardano",

    "dogecoin": "dogecoin",
    "doge": "dogecoin",

    "ripple": "ripple",
    "xrp": "ripple",

    "polkadot": "polkadot",
    "dot": "polkadot",

    "litecoin": "litecoin",
    "ltc": "litecoin"
}


def find_currency(text):
    text = text.lower().strip()

    # Look for currency codes first
    codes = re.findall(r"\b[A-Z]{3}\b", text.upper())

    for code in codes:
        if code in CURRENCIES.values():
            return code

    # Then look for currency names
    for name, code in sorted(
        CURRENCIES.items(),
        key=lambda x: len(x[0]),
        reverse=True
    ):
        if name in text:
            return code

    return None


def find_crypto(text):
    text = text.lower().strip()

    for name, coin_id in sorted(
        CRYPTO.items(),
        key=lambda x: len(x[0]),
        reverse=True
    ):
        if re.search(r"\b" + re.escape(name) + r"\b", text):
            return coin_id

    return None


def classify_query(query: str):

    query_lower = query.lower()

    crypto = find_crypto(query)

    if crypto:
        return {
            "type": "crypto",
            "coin_id": crypto
        }

    # Detect currency pair
    currency_codes = re.findall(
        r"\b[A-Z]{3}\b",
        query.upper()
    )

    valid_codes = [
        code for code in currency_codes
        if code in CURRENCIES.values()
    ]

    if len(valid_codes) >= 2:
        return {
            "type": "currency",
            "base": valid_codes[0],
            "target": valid_codes[1]
        }

    # Handle "USD to INR", "dollar to rupee", etc.
    words = re.split(r"\s+(?:to|vs|against|\/)\s+", query_lower)

    if len(words) >= 2:

        base = find_currency(words[0])
        target = find_currency(words[1])

        if base and target:
            return {
                "type": "currency",
                "base": base,
                "target": target
            }

    # Ask Gemini if local matching failed
    prompt = f"""
Classify this market query.

Possible types:
crypto
currency

For crypto, identify the cryptocurrency.
For currency, identify the base and target currency.

Return ONLY one of:

crypto
currency
unknown

Query:
{query}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt
    )

    result = response.text.strip().lower()

    if "crypto" in result:
        return {
            "type": "crypto",
            "coin_id": "bitcoin"
        }

    if "currency" in result:

        # Try to extract currencies again
        currencies = re.findall(
            r"\b[A-Z]{3}\b",
            query.upper()
        )

        currencies = [
            c for c in currencies
            if c in CURRENCIES.values()
        ]

        if len(currencies) >= 2:
            return {
                "type": "currency",
                "base": currencies[0],
                "target": currencies[1]
            }

    return {
        "type": "unknown"
    }