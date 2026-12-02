
from fastapi import FastAPI, HTTPException
import pandas as pd
import joblib
import os

from app.schemas import IrisInput, IrisPrediction


# Initialize FastAPI
app = FastAPI(
    title="Iris Flower Prediction API",
    description="Machine Learning API using FastAPI",
    version="1.0.0"
)


# Load trained model
MODEL_PATH = "models/iris_model.joblib"
INFO_PATH = "models/model_info.joblib"

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        "Model not found. Run python train.py first."
    )

model = joblib.load(MODEL_PATH)
model_info = joblib.load(INFO_PATH)


# Home Endpoint
@app.get("/")
def home():

    return {
        "message": "Welcome to Iris Flower Prediction API",
        "model": model_info["model_name"],
        "accuracy": model_info["accuracy"],
        "documentation": "/docs"
    }


# Health Check Endpoint
@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# Prediction Endpoint
@app.post("/predict", response_model=IrisPrediction)
def predict(data: IrisInput):

    try:

        input_data = pd.DataFrame(
            [[
                data.sepal_length,
                data.sepal_width,
                data.petal_length,
                data.petal_width
            ]],
            columns=model_info["features"]
        )

        # Prediction
        prediction = int(model.predict(input_data)[0])

        # Prediction Probability
        probabilities = model.predict_proba(input_data)[0]

        confidence = float(max(probabilities))

        # Convert prediction to species
        species = model_info["classes"][prediction]

        return {
            "prediction": species,
            "prediction_id": prediction,
            "confidence": round(confidence * 100, 2),
            "model_name": model_info["model_name"]
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
