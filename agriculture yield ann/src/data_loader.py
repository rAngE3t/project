
from datasets import load_dataset
import pandas as pd
import os

# Create data folder
os.makedirs("data", exist_ok=True)

# Load Hugging Face dataset
dataset = load_dataset(
    "dhyann2815/india-crop-yield-prediction"
)

# Convert dataset into pandas DataFrames
train_df = dataset["train"].to_pandas()
test_df = dataset["test"].to_pandas()

# Save datasets locally
train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print("Dataset downloaded successfully!")

print("\nTraining Dataset Shape:")
print(train_df.shape)

print("\nTesting Dataset Shape:")
print(test_df.shape)

print("\nDataset Columns:")
print(train_df.columns.tolist())

print("\nFirst 5 Records:")
print(train_df.head())

print("\nMissing Values:")
print(train_df.isnull().sum())
