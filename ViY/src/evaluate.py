import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# Load test datasets
X_test = np.load("models/X_test.npy")
y_test = np.load("models/y_test.npy")

# Load trained model
model = load_model("models/best_rnn.keras")

print("Model loaded successfully!")

# Predict probabilities
y_pred_prob = model.predict(X_test)

# Convert probabilities into binary classes
y_pred = (y_pred_prob >= 0.5).astype(int).flatten()

print("Predictions completed!")

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"]
    )
)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("RNN Confusion Matrix")

plt.savefig("models/confusion_matrix.png")
plt.show()

import json

with open("models/training_history.json", "w") as f:
    json.dump(history.history, f)

import json

with open("models/training_history.json", "r") as f:
    history = json.load(f)

plt.figure(figsize=(8, 5))

plt.plot(history["accuracy"], label="Training Accuracy")
plt.plot(history["val_accuracy"], label="Validation Accuracy")

plt.title("RNN Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.savefig("models/accuracy_graph.png")
plt.show()

plt.figure(figsize=(8, 5))

plt.plot(history["loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")

plt.title("RNN Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.savefig("models/loss_graph.png")
plt.show()

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_pred_prob.flatten()
)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"RNN AUC = {roc_auc:.3f}"
)

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")
plt.legend()

plt.savefig("models/roc_curve.png")
plt.show()

print("ROC AUC:", roc_auc)

