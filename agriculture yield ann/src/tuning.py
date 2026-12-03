
import os
import itertools
import numpy as np
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# -----------------------------------
# 1. Load training and validation data
# -----------------------------------

X_train = np.load("data/processed/X_train.npy")
X_val = np.load("data/processed/X_val.npy")

y_train = np.load("data/processed/y_train.npy")
y_val = np.load("data/processed/y_val.npy")

os.makedirs("models", exist_ok=True)

# -----------------------------------
# 2. Define hyperparameters
# -----------------------------------

learning_rates = [0.001, 0.0005]
batch_sizes = [32, 64]

architectures = [
    [128, 64, 32],
    [64, 32]
]

dropout_rates = [0.2, 0.3]

best_val_loss = float("inf")
best_config = None

results = []

# -----------------------------------
# 3. Experiment combinations
# -----------------------------------

experiments = itertools.product(
    learning_rates,
    batch_sizes,
    architectures,
    dropout_rates
)

for index, (
    lr,
    batch_size,
    neurons,
    dropout_rate
) in enumerate(experiments, start=1):

    print(f"\nExperiment {index}")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    # --------------------------------
    # 4. Build ANN
    # --------------------------------

    model = Sequential()

    model.add(
        Input(shape=(X_train.shape[1],))
    )

    for units in neurons:
        model.add(
            Dense(units, activation="relu")
        )

        model.add(
            Dropout(dropout_rate)
        )

    model.add(
        Dense(1, activation="linear")
    )

    # --------------------------------
    # 5. Compile model
    # --------------------------------

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=lr
        ),
        loss="mse",
        metrics=["mae"]
    )

    # --------------------------------
    # 6. Early stopping
    # --------------------------------

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    # --------------------------------
    # 7. Train model
    # --------------------------------

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=0
    )

    # --------------------------------
    # 8. Get best validation loss
    # --------------------------------

    val_loss = min(
        history.history["val_loss"]
    )

    print("Learning Rate:", lr)
    print("Batch Size:", batch_size)
    print("Architecture:", neurons)
    print("Dropout:", dropout_rate)
    print("Validation Loss:", val_loss)

    results.append({
        "learning_rate": lr,
        "batch_size": batch_size,
        "architecture": str(neurons),
        "dropout": dropout_rate,
        "val_loss": val_loss
    })

    # --------------------------------
    # 9. Save best model
    # --------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_config = {
            "learning_rate": lr,
            "batch_size": batch_size,
            "architecture": neurons,
            "dropout": dropout_rate
        }

        model.save(
            "models/best_tuned_model.keras"
        )

# -----------------------------------
# 10. Save experiment results
# -----------------------------------

import pandas as pd

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="val_loss"
)

results_df.to_csv(
    "outputs/tuning_results.csv",
    index=False
)

print("\n========== BEST CONFIGURATION ==========")

print(best_config)
print("Best Validation Loss:", best_val_loss)

print("\nBest model saved successfully!")
