import os
from google import genai


def generate_content(
    topic,
    content_type,
    tone,
    length
):

    api_key = os.getenv("GEMINI_API_KEY")

    # Mock mode when API key is unavailable
    if not api_key:
        return f"""
        [DEMO CONTENT]

        Content Type: {content_type}
        Topic: {topic}
        Tone: {tone}
        Length: {length}

        This is sample AI-generated content.

        Topic: {topic}

        Introduction:
        Explore the importance of {topic} and
        understand how it can create value.

        Main Content:
        {topic} is an important subject in today's
        digital world. Understanding its benefits,
        applications and opportunities can help
        individuals and businesses make better decisions.

        Conclusion:
        Start exploring {topic} today and discover
        new opportunities.
        """

    try:

        client = genai.Client(api_key=api_key)

        prompt = f"""
        You are a professional content writer.

        Generate high-quality content.

        Topic: {topic}
        Content Type: {content_type}
        Writing Tone: {tone}
        Content Length: {length}

        Requirements:
        - Write original content.
        - Use clear formatting.
        - Make content engaging.
        - Avoid unnecessary repetition.
        - Include headings where appropriate.
        """

        response = client.models.generate_content(
            model=os.getenv(
                "GEMINI_MODEL",
                "gemini-3.5-flash-lite"
            ),
            contents=prompt
        )

        return response.text

    except Exception as e:
        raise RuntimeError(f"AI generation failed: {str(e)}")