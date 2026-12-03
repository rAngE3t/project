
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------------
# 1. Load test dataset
# -----------------------------------

X_test = np.load("data/processed/X_test.npy")

y_test_original = np.load(
    "data/processed/y_test_original.npy"
)

# -----------------------------------
# 2. Load trained ANN
# -----------------------------------

model = tf.keras.models.load_model(
    "models/crop_yield_ann.keras"
)

# -----------------------------------
# 3. Generate predictions
# -----------------------------------

y_pred_scaled = model.predict(
    X_test,
    verbose=0
)

# -----------------------------------
# 4. Reverse target scaling
# -----------------------------------

target_scaler = joblib.load(
    "models/target_scaler.pkl"
)

y_pred = target_scaler.inverse_transform(
    y_pred_scaled
).flatten()

# -----------------------------------
# 5. Calculate evaluation metrics
# -----------------------------------

mae = mean_absolute_error(
    y_test_original,
    y_pred
)

mse = mean_squared_error(
    y_test_original,
    y_pred
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test_original,
    y_pred
)

print("\n========== ANN EVALUATION ==========")

print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

# -----------------------------------
# 6. Save prediction results
# -----------------------------------

os.makedirs("outputs", exist_ok=True)

results = pd.DataFrame({
    "Actual_Yield": y_test_original,
    "Predicted_Yield": y_pred
})

results["Error"] = (
    results["Actual_Yield"] -
    results["Predicted_Yield"]
)

results.to_csv(
    "outputs/predictions.csv",
    index=False
)

# -----------------------------------
# 7. Actual vs Predicted plot
# -----------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test_original,
    y_pred,
    alpha=0.5
)

min_value = min(
    y_test_original.min(),
    y_pred.min()
)

max_value = max(
    y_test_original.max(),
    y_pred.max()
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    "r--"
)

plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")

plt.title("Actual vs Predicted Crop Yield")

plt.savefig(
    "outputs/actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# -----------------------------------
# 8. Residual plot
# -----------------------------------

residuals = (
    y_test_original - y_pred
)

plt.figure(figsize=(8, 5))

plt.scatter(
    y_pred,
    residuals,
    alpha=0.5
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted Yield")
plt.ylabel("Residual Error")

plt.title("Residual Error Plot")

plt.savefig(
    "outputs/residual_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nEvaluation completed!")
print("Results saved in outputs/")
