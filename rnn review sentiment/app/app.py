
import os
import pickle
import numpy as np

from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Model configuration
MODEL_PATH = "models/tuned_best_rnn.keras"
TOKENIZER_PATH = "models/tokenizer.pkl"

MAX_LEN = 200

# Load model
model = load_model(MODEL_PATH)

# Load tokenizer
with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)


def predict_sentiment(review):

    sequences = tokenizer.texts_to_sequences([review])

    padded = pad_sequences(
        sequences,
        maxlen=MAX_LEN
    )

    prediction = float(
        model.predict(padded, verbose=0)[0][0]
    )

    sentiment = (
        "Positive" if prediction >= 0.5
        else "Negative"
    )

    confidence = (
        prediction if prediction >= 0.5
        else 1 - prediction
    )

    return {
        "sentiment": sentiment,
        "confidence": round(confidence * 100, 2),
        "positive_probability": round(prediction * 100, 2),
        "negative_probability": round(
            (1 - prediction) * 100, 2
        )
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True) or {}

    review = data.get("review", "").strip()

    if not review:
        return jsonify({
            "error": "Please enter a movie review."
        }), 400

    result = predict_sentiment(review)

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)
