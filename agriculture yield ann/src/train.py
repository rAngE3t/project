
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# -----------------------------------
# 1. Set random seeds
# -----------------------------------

tf.random.set_seed(42)
np.random.seed(42)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# -----------------------------------
# 2. Load processed datasets
# -----------------------------------

X_train = np.load("data/processed/X_train.npy")
X_val = np.load("data/processed/X_val.npy")

y_train = np.load("data/processed/y_train.npy")
y_val = np.load("data/processed/y_val.npy")

print("Training input shape:", X_train.shape)
print("Validation input shape:", X_val.shape)

# -----------------------------------
# 3. Build ANN architecture
# -----------------------------------

model = Sequential([
    Input(shape=(X_train.shape[1],)),

    Dense(128, activation="relu"),
    Dropout(0.2),

    Dense(64, activation="relu"),
    Dropout(0.2),

    Dense(32, activation="relu"),

    Dense(1, activation="linear")
])

# -----------------------------------
# 4. Compile ANN
# -----------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=["mae"]
)

# Display architecture
model.summary()

# -----------------------------------
# 5. Configure callbacks
# -----------------------------------

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    filepath="models/crop_yield_ann.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=0.00001,
    verbose=1
)

# -----------------------------------
# 6. Train ANN
# -----------------------------------

history = model.fit(
    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=100,
    batch_size=32,

    callbacks=[
        early_stopping,
        checkpoint,
        reduce_lr
    ],

    verbose=1
)

# -----------------------------------
# 7. Save final training history
# -----------------------------------

np.save(
    "outputs/training_history.npy",
    history.history
)

# Save final model as well
model.save("models/crop_yield_ann_final.keras")

print("\nANN training completed!")
print("Best model: models/crop_yield_ann.keras")
print("Final model: models/crop_yield_ann_final.keras")

# -----------------------------------
# 8. Plot training and validation loss
# -----------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("ANN Training vs Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    "outputs/loss_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# -----------------------------------
# 9. Plot MAE
# -----------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["mae"],
    label="Training MAE"
)

plt.plot(
    history.history["val_mae"],
    label="Validation MAE"
)

plt.title("ANN Training vs Validation MAE")
plt.xlabel("Epochs")
plt.ylabel("MAE")
plt.legend()
plt.grid(True)

plt.savefig(
    "outputs/mae_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
