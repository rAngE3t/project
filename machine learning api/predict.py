
import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/iris_model.joblib")

# Load model information
model_info = joblib.load("models/model_info.joblib")

# New flower measurements
new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=model_info["features"]
)

# Predict species
prediction = model.predict(new_flower)[0]

# Predict probabilities
probabilities = model.predict_proba(new_flower)[0]

# Get flower name
species = model_info["classes"][prediction]

confidence = max(probabilities) * 100

print("Predicted Flower:", species)
print("Prediction ID:", prediction)
print("Confidence:", round(confidence, 2), "%")
