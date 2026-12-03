from flask import Blueprint, request, jsonify, render_template

from app.services.ai_service import generate_content

main = Blueprint("main", __name__)


@main.route("/")
def home():

    return render_template("index.html")


@main.route("/api/generate", methods=["POST"])
def generate():

    try:

        data = request.get_json(silent=True) or {}

        topic = data.get("topic", "").strip()

        content_type = data.get(
            "content_type",
            "Blog"
        )

        tone = data.get(
            "tone",
            "Professional"
        )

        length = data.get(
            "length",
            "Medium"
        )

        if not topic:

            return jsonify({
                "error": "Please enter a topic."
            }), 400

        if len(topic) > 500:

            return jsonify({
                "error": "Topic must be 500 characters or fewer."
            }), 400

        content = generate_content(
            topic,
            content_type,
            tone,
            length
        )

        return jsonify({
            "success": True,
            "content": content
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500