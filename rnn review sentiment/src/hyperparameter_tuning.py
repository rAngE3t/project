
import os
import pickle
import mlflow
import mlflow.tensorflow
import tensorflow as tf
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    SimpleRNN,
    Dense,
    Dropout
)
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Configuration
MAX_LEN = 200
VOCAB_SIZE = 10000

os.makedirs("models", exist_ok=True)

# Load tokenizer
with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load dataset
import pandas as pd

df = pd.read_csv("data/IMDB Dataset.csv")

X = tokenizer.texts_to_sequences(df["review"].astype(str))
X = pad_sequences(X, maxlen=MAX_LEN)

y = df["sentiment"].map({
    "positive": 1,
    "negative": 0
}).values

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# MLflow setup
mlflow.set_experiment("IMDB_RNN_Hyperparameter_Tuning")

best_accuracy = 0

# Hyperparameter combinations
experiments = [
    {
        "units": 32,
        "embedding_dim": 64,
        "dropout": 0.2,
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 5,
        "optimizer": "adam"
    },
    {
        "units": 64,
        "embedding_dim": 128,
        "dropout": 0.3,
        "learning_rate": 0.0005,
        "batch_size": 64,
        "epochs": 10,
        "optimizer": "adam"
    },
    {
        "units": 64,
        "embedding_dim": 64,
        "dropout": 0.5,
        "learning_rate": 0.0001,
        "batch_size": 32,
        "epochs": 10,
        "optimizer": "rmsprop"
    }
]

for i, params in enumerate(experiments):

    with mlflow.start_run(run_name=f"RNN_Tuning_{i+1}"):

        mlflow.log_params(params)

        model = Sequential([
            Embedding(
                input_dim=VOCAB_SIZE,
                output_dim=params["embedding_dim"],
                mask_zero=True
            ),
            SimpleRNN(params["units"]),
            Dropout(params["dropout"]),
            Dense(1, activation="sigmoid")
        ])

        if params["optimizer"] == "adam":
            optimizer = Adam(
                learning_rate=params["learning_rate"]
            )
        else:
            optimizer = RMSprop(
                learning_rate=params["learning_rate"]
            )

        model.compile(
            optimizer=optimizer,
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=params["epochs"],
            batch_size=params["batch_size"],
            verbose=1
        )

        loss, accuracy = model.evaluate(
            X_test,
            y_test,
            verbose=0
        )

        predictions = (
            model.predict(X_test, verbose=0) > 0.5
        ).astype(int).ravel()

        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)

        mlflow.log_metric("test_loss", float(loss))
        mlflow.log_metric("test_accuracy", float(accuracy))
        mlflow.log_metric("precision", float(precision))
        mlflow.log_metric("recall", float(recall))
        mlflow.log_metric("f1_score", float(f1))

        mlflow.tensorflow.log_model(
            model,
            name="rnn_model"
        )

        print(f"\nExperiment {i+1}")
        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            model.save(
                "models/tuned_best_rnn.keras"
            )

            print("New best model saved!")

print("\nHyperparameter tuning completed!")
print("Best Accuracy:", best_accuracy)
