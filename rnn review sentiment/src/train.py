import numpy as np
import os
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    SimpleRNN,
    Dense,
    Dropout
)
from tensorflow.keras.optimizers import Adam

X_train = np.load("models/X_train.npy")
X_val = np.load("models/X_val.npy")

y_train = np.load("models/y_train.npy")
y_val = np.load("models/y_val.npy")

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)

MAX_WORDS = 20000
MAX_LEN = 300

EMBEDDING_DIM = 128
RNN_UNITS = 64

DROPOUT_RATE = 0.3
LEARNING_RATE = 0.001

EPOCHS = 5
BATCH_SIZE = 64

def build_rnn_model():

    model = Sequential([

        # Word embedding
        Embedding(
            input_dim=MAX_WORDS,
            output_dim=EMBEDDING_DIM,
            input_length=MAX_LEN,
            mask_zero=True
        ),

        # Recurrent layer
        SimpleRNN(
            RNN_UNITS,
            activation="tanh"
        ),

        # Reduce overfitting
        Dropout(DROPOUT_RATE),

        # Output layer
        Dense(1, activation="sigmoid")
    ])

    return model

    model = build_rnn_model()

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),

    loss="binary_crossentropy",

    metrics=["accuracy"]
)

model.summary()

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

os.makedirs("models", exist_ok=True)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/best_rnn.keras",
    monitor="val_loss",
    save_best_only=True
)

history = model.fit(
    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=EPOCHS,
    batch_size=BATCH_SIZE,

    callbacks=[early_stop, checkpoint]
)

model.save("models/rnn_sentiment_model.keras")

print("RNN model saved successfully!")

