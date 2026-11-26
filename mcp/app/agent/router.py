import json
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

ROUTER_PROMPT = """
You are an intelligent Visa and Travel Assistant.

Decide which source should answer the user's request.

Available sources:

1. RAG
Use RAG for:
- Visa requirements
- Immigration rules
- Required documents
- Visa eligibility
- Visa procedures
- Visa restrictions
- Immigration information

2. MCP
Use MCP for:
- Live flights
- Live hotels
- Current weather
- Current currency rates

3. BOTH
Use BOTH when the question requires immigration knowledge
AND live travel information.

Return ONLY valid JSON.

Format:

{
    "route": "RAG | MCP | BOTH",
    "reason": "short explanation"
}
"""


def route_question(question: str):

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL"),
        contents=f"""
{ROUTER_PROMPT}

User question:
{question}
"""
    )

    text = response.text.strip()

    # Remove markdown JSON fences if Gemini returns them
    text = text.replace("```json", "").replace("```", "").strip()

    return json.loads(text)