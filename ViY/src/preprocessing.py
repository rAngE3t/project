import pandas as pd
import numpy as np
import re
import pickle
import os

from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def clean_text(text):

    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove special characters and punctuation
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

    df = pd.read_csv(r"C:\Users\range\Downloads\archive (57)\IMDB Dataset.csv")

df["review"] = df["review"].apply(clean_text)

print(df.head())

df["sentiment"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})

print(df["sentiment"].value_counts())

X = df["review"]
y = df["sentiment"]

# 80% training, 20% remaining
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Split remaining 20% into validation and testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# Maximum vocabulary size
MAX_WORDS = 20000

# Initialize tokenizer
tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>"
)

# Learn vocabulary ONLY from training data
tokenizer.fit_on_texts(X_train)

# Convert text into numerical sequences
X_train_seq = tokenizer.texts_to_sequences(X_train)
X_val_seq = tokenizer.texts_to_sequences(X_val)
X_test_seq = tokenizer.texts_to_sequences(X_test)

print(X_train_seq[0][:20])

MAX_LEN = 300

X_train_pad = pad_sequences(
    X_train_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_val_pad = pad_sequences(
    X_val_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_test_pad = pad_sequences(
    X_test_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

print("Training:", X_train_pad.shape)
print("Validation:", X_val_pad.shape)
print("Testing:", X_test_pad.shape)

os.makedirs("models", exist_ok=True)

with open("models/tokenizer.pkl", "wb") as file:
    pickle.dump(tokenizer, file)

print("Tokenizer saved successfully!")

np.save("models/X_train.npy", X_train_pad)
np.save("models/X_val.npy", X_val_pad)
np.save("models/X_test.npy", X_test_pad)

np.save("models/y_train.npy", y_train.to_numpy())
np.save("models/y_val.npy", y_val.to_numpy())
np.save("models/y_test.npy", y_test.to_numpy())

print("Processed datasets saved!")



