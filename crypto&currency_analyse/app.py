import os

from flask import (
    Flask,
    request,
    jsonify,
    render_template
)

from dotenv import load_dotenv
from google import genai

from router import classify_query
from providers.crypto import get_crypto_history
from providers.currency import get_fx_history
from analysis import (
    analyze_series,
    prepare_chart_data
)


load_dotenv()

app = Flask(__name__)

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


@app.route("/")
def home():
    return render_template("index.html")


@app.route(
    "/mcp/tools/market_query",
    methods=["POST"]
)
def market_query():

    try:

        data = request.get_json()

        if not data or "query" not in data:

            return jsonify({
                "error": "Please enter a market query."
            }), 400

        query = data["query"].strip()

        if not query:

            return jsonify({
                "error": "Query cannot be empty."
            }), 400

        # --------------------------------
        # 1. Classify user query
        # --------------------------------

        classification = classify_query(query)

        market_type = classification["type"]

        # --------------------------------
        # 2. Fetch market data
        # --------------------------------

        if market_type == "crypto":

            coin_id = classification["coin_id"]

            market_data = get_crypto_history(
                coin_id=coin_id,
                days=30
            )

            asset_name = coin_id.title()

            base_info = {
                "coin_id": coin_id
            }

        elif market_type == "currency":

            base = classification["base"]
            target = classification["target"]

            market_data = get_fx_history(
                base=base,
                target=target,
                days=30
            )

            asset_name = f"{base}/{target}"

            base_info = {
                "base": base,
                "target": target
            }

        else:

            return jsonify({
                "error": (
                    "I couldn't identify the currency "
                    "or cryptocurrency. Try something "
                    "like 'Bitcoin' or 'USD to INR'."
                )
            }), 400

        # --------------------------------
        # 3. Pandas analysis
        # --------------------------------

        stats = analyze_series(
            market_data
        )

        # --------------------------------
        # 4. Chart data
        # --------------------------------

        chart_data = prepare_chart_data(
            market_data
        )

        # --------------------------------
        # 5. Gemini explanation
        # --------------------------------

        prompt = f"""
You are a financial data analyst.

Analyze the following {market_type}:

Asset:
{asset_name}

Statistics:
{stats}

Write a short, easy-to-understand
analysis for the user.

Mention:
- overall performance
- trend
- volatility
- whether the asset increased or decreased

Do not give financial advice.

Keep the response between 3 and 5 sentences.
"""

        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt
        )

        summary = response.text.strip()

        # --------------------------------
        # 6. Return result
        # --------------------------------

        return jsonify({

            "success": True,

            "type": market_type,

            "asset": asset_name,

            "details": base_info,

            "stats": stats,

            "chart": chart_data,

            "summary": summary

        })

    except Exception as e:

        print("ERROR:", e)

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )