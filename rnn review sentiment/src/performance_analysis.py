
import os
import json
import pickle
import mlflow
import mlflow.tensorflow
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve
)

from tensorflow.keras.preprocessing.sequence import pad_sequences


# ------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------

DATA_PATH = "data/IMDB Dataset.csv"

TOKENIZER_PATH = "models/tokenizer.pkl"

BASELINE_MODEL_PATH = "models/best_rnn.keras"

TUNED_MODEL_PATH = "models/tuned_best_rnn.keras"

HISTORY_PATH = "models/training_history.json"

REPORT_DIR = "reports"

FIGURE_DIR = "reports/figures"

MAX_LEN = 200

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------

df = pd.read_csv(DATA_PATH)

X_text = df["review"].astype(str)

y = df["sentiment"].map({
    "positive": 1,
    "negative": 0
}).values


# ------------------------------------------------
# 3. LOAD TOKENIZER
# ------------------------------------------------

with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)

X = tokenizer.texts_to_sequences(X_text)

X = pad_sequences(
    X,
    maxlen=MAX_LEN
)


# ------------------------------------------------
# 4. TEST DATA SPLIT
# ------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ------------------------------------------------
# 5. LOAD MODELS
# ------------------------------------------------

baseline_model = tf.keras.models.load_model(
    BASELINE_MODEL_PATH
)

tuned_model = tf.keras.models.load_model(
    TUNED_MODEL_PATH
)


# ------------------------------------------------
# 6. PREDICTION FUNCTION
# ------------------------------------------------

def evaluate_model(model, model_name):

    probabilities = model.predict(
        X_test,
        verbose=0
    ).ravel()

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    metrics = {
        "accuracy": accuracy_score(
            y_test, predictions
        ),

        "precision": precision_score(
            y_test, predictions
        ),

        "recall": recall_score(
            y_test, predictions
        ),

        "f1_score": f1_score(
            y_test, predictions
        ),

        "roc_auc": roc_auc_score(
            y_test, probabilities
        )
    }

    print("\n", model_name)
    print("-" * 40)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Negative", "Positive"]
        )
    )

    return predictions, probabilities, metrics


# ------------------------------------------------
# 7. EVALUATE BOTH MODELS
# ------------------------------------------------

baseline_predictions, baseline_probs, baseline_metrics = (
    evaluate_model(baseline_model, "Baseline RNN")
)

tuned_predictions, tuned_probs, tuned_metrics = (
    evaluate_model(tuned_model, "Tuned RNN")
)


# ------------------------------------------------
# 8. CONFUSION MATRIX
# ------------------------------------------------

cm = confusion_matrix(
    y_test,
    tuned_predictions
)

plt.figure(figsize=(7, 5))

plt.imshow(cm, cmap="Blues")
plt.title("Tuned RNN Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["Negative", "Positive"])
plt.yticks([0, 1], ["Negative", "Positive"])

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, cm[i, j],
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()

plt.savefig(
    f"{FIGURE_DIR}/confusion_matrix.png"
)

plt.close()


# ------------------------------------------------
# 9. ROC CURVE
# ------------------------------------------------

fpr, tpr, thresholds = roc_curve(
    y_test,
    tuned_probs
)

auc_score = roc_auc_score(
    y_test,
    tuned_probs
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"Tuned RNN AUC = {auc_score:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()
plt.grid()

plt.savefig(
    f"{FIGURE_DIR}/roc_curve.png"
)

plt.close()


# ------------------------------------------------
# 10. PRECISION RECALL CURVE
# ------------------------------------------------

precision, recall, thresholds = precision_recall_curve(
    y_test,
    tuned_probs
)

plt.figure(figsize=(7, 5))

plt.plot(recall, precision)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision-Recall Curve")

plt.grid()

plt.savefig(
    f"{FIGURE_DIR}/precision_recall_curve.png"
)

plt.close()


# ------------------------------------------------
# 11. TRAINING HISTORY
# ------------------------------------------------

if os.path.exists(HISTORY_PATH):

    with open(HISTORY_PATH, "r") as file:
        history = json.load(file)

    plt.figure(figsize=(8, 5))

    if "loss" in history:
        plt.plot(
            history["loss"],
            label="Training Loss"
        )

    if "val_loss" in history:
        plt.plot(
            history["val_loss"],
            label="Validation Loss"
        )

    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()

    plt.savefig(
        f"{FIGURE_DIR}/loss_curve.png"
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    if "accuracy" in history:
        plt.plot(
            history["accuracy"],
            label="Training Accuracy"
        )

    if "val_accuracy" in history:
        plt.plot(
            history["val_accuracy"],
            label="Validation Accuracy"
        )

    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()

    plt.savefig(
        f"{FIGURE_DIR}/accuracy_curve.png"
    )

    plt.close()

else:
    print("Training history file not found.")


# ------------------------------------------------
# 12. MODEL COMPARISON
# ------------------------------------------------

comparison = pd.DataFrame(
    [
        {
            "Model": "Baseline RNN",
            **baseline_metrics
        },
        {
            "Model": "Tuned RNN",
            **tuned_metrics
        }
    ]
)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    f"{REPORT_DIR}/model_comparison.csv",
    index=False
)


# ------------------------------------------------
# 13. SAVE FINAL REPORT
# ------------------------------------------------

report = {
    "baseline_rnn": baseline_metrics,
    "tuned_rnn": tuned_metrics,
    "best_model": "Tuned RNN",
    "test_samples": int(len(y_test))
}

with open(
    f"{REPORT_DIR}/performance_report.json",
    "w"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


# ------------------------------------------------
# 14. MLFLOW LOGGING
# ------------------------------------------------

mlflow.set_experiment(
    "IMDB_RNN_Final_Evaluation"
)

with mlflow.start_run(
    run_name="Final_Tuned_RNN_Evaluation"
):

    mlflow.log_params({
        "model": "Tuned RNN",
        "max_length": MAX_LEN,
        "test_samples": len(y_test)
    })

    for name, value in tuned_metrics.items():
        mlflow.log_metric(name, float(value))

    mlflow.log_artifacts(REPORT_DIR)

print("\nPhase 8 Evaluation Completed!")

print("Reports saved inside:", REPORT_DIR)
