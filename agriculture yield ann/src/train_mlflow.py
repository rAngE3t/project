
import os
import numpy as np
import tensorflow as tf
import mlflow

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# -----------------------------------
# 1. Reproducibility
# -----------------------------------

tf.keras.utils.set_random_seed(42)

os.makedirs("models", exist_ok=True)

# -----------------------------------
# 2. Load processed data
# -----------------------------------

X_train = np.load("data/processed/X_train.npy")
X_val = np.load("data/processed/X_val.npy")

y_train = np.load("data/processed/y_train.npy")
y_val = np.load("data/processed/y_val.npy")

# -----------------------------------
# 3. Configure MLflow
# -----------------------------------

mlflow.set_tracking_uri("file:./mlruns")

mlflow.set_experiment(
    "Agriculture-Crop-Yield-ANN"
)

# -----------------------------------
# 4. Define hyperparameters
# -----------------------------------

learning_rate = 0.001
batch_size = 32
epochs = 100
dropout_rate = 0.2

neurons = [128, 64, 32]

# -----------------------------------
# 5. Start MLflow experiment
# -----------------------------------

with mlflow.start_run(
    run_name="ANN_Baseline"
) as run:

    # --------------------------------
    # 6. Log parameters
    # --------------------------------

    mlflow.log_params({
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs": epochs,
        "dropout_rate": dropout_rate,
        "hidden_layers": str(neurons),
        "optimizer": "Adam",
        "loss_function": "MSE",
        "activation": "ReLU",
        "output_activation": "Linear",
        "model_type": "ANN",
        "input_features": X_train.shape[1]
    })

    mlflow.set_tags({
        "project": "Agriculture Yield Prediction",
        "framework": "TensorFlow",
        "dataset": "Hugging Face India Crop Yield"
    })

    # --------------------------------
    # 7. Build ANN
    # --------------------------------

    model = Sequential([
        Input(shape=(X_train.shape[1],)),

        Dense(128, activation="relu"),
        Dropout(dropout_rate),

        Dense(64, activation="relu"),
        Dropout(dropout_rate),

        Dense(32, activation="relu"),

        Dense(1, activation="linear")
    ])

    # --------------------------------
    # 8. Compile model
    # --------------------------------

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="mse",
        metrics=["mae"]
    )

    # --------------------------------
    # 9. Early stopping
    # --------------------------------

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True
    )

    # --------------------------------
    # 10. Train ANN
    # --------------------------------

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=1
    )

    # --------------------------------
    # 11. Log metrics for every epoch
    # --------------------------------

    for epoch in range(len(history.history["loss"])):

        mlflow.log_metrics({
            "train_loss": float(
                history.history["loss"][epoch]
            ),
            "validation_loss": float(
                history.history["val_loss"][epoch]
            ),
            "train_mae": float(
                history.history["mae"][epoch]
            ),
            "validation_mae": float(
                history.history["val_mae"][epoch]
            )
        }, step=epoch)

    # --------------------------------
    # 12. Save local model
    # --------------------------------

    model.save(
        "models/crop_yield_mlflow.keras"
    )

    # --------------------------------
    # 13. Log model into MLflow
    # --------------------------------

    mlflow.keras.log_model(
        model,
        name="crop-yield-ann"
    )

    # --------------------------------
    # 14. Log preprocessing artifacts
    # --------------------------------

    mlflow.log_artifact(
        "models/preprocessor.pkl"
    )

    mlflow.log_artifact(
        "models/target_scaler.pkl"
    )

    # --------------------------------
    # 15. Log final validation metrics
    # --------------------------------

    best_val_loss = min(
        history.history["val_loss"]
    )

    best_val_mae = min(
        history.history["val_mae"]
    )

    mlflow.log_metrics({
        "best_validation_loss": float(best_val_loss),
        "best_validation_mae": float(best_val_mae)
    })

    print("\nMLflow experiment completed!")

    print("Run ID:", run.info.run_id)

    print("Best Validation Loss:", best_val_loss)

    print("Best Validation MAE:", best_val_mae)
