
from flask import Flask, render_template, request
from recommender import BookRecommender

app = Flask(__name__)

# Initialize recommendation engine
recommender = BookRecommender()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def recommend():

    book_title = request.form.get("book_title", "").strip()

    if not book_title:
        return render_template(
            "index.html",
            error="Please enter a book title."
        )

    results = recommender.recommend_books(
        book_title,
        n_recommendations=10
    )

    if isinstance(results, dict) and "error" in results:
        return render_template(
            "index.html",
            error=results["error"]
        )

    return render_template(
        "recommendations.html",
        book_title=book_title,
        recommendations=results
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
