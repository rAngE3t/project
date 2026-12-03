
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# ---------------------------------
# 1. Create directories
# ---------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# ---------------------------------
# 2. Load datasets
# ---------------------------------

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

# ---------------------------------
# 3. Define features and target
# ---------------------------------

numeric_features = [
    "Year",
    "Area",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide"
]

categorical_features = [
    "State",
    "Crop",
    "Season"
]

target = "Yield"

all_features = numeric_features + categorical_features

# Check required columns
required_columns = all_features + [target]

for column in required_columns:
    if column not in train_df.columns:
        raise ValueError(f"Missing training column: {column}")

    if column not in test_df.columns:
        raise ValueError(f"Missing testing column: {column}")

# ---------------------------------
# 4. Data cleaning
# ---------------------------------

# Remove duplicate training records
train_df = train_df.drop_duplicates().copy()

# Convert numerical columns into numeric types
for column in numeric_features + [target]:
    train_df[column] = pd.to_numeric(
        train_df[column], errors="coerce"
    )

for column in numeric_features:
    test_df[column] = pd.to_numeric(
        test_df[column], errors="coerce"
    )

# Replace infinite values with missing values
train_df = train_df.replace(
    [np.inf, -np.inf], np.nan
)

test_df = test_df.replace(
    [np.inf, -np.inf], np.nan
)

# Remove rows where target is missing or infinite
train_df = train_df.dropna(subset=[target])

# ---------------------------------
# 5. Separate X and y
# ---------------------------------

X = train_df[all_features]
y = train_df[target]

X_test = test_df[all_features]
y_test = test_df[target]

# Remove test rows with missing target
valid_test = y_test.notna()

X_test = X_test.loc[valid_test]
y_test = y_test.loc[valid_test]

# ---------------------------------
# 6. Split training and validation
# ---------------------------------

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# ---------------------------------
# 7. Numerical preprocessing
# ---------------------------------

numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)

# ---------------------------------
# 8. Categorical preprocessing
# ---------------------------------

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

# ---------------------------------
# 9. Combine transformations
# ---------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            numeric_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)

# Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation and testing data
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# ---------------------------------
# 10. Scale target variable
# ---------------------------------

target_scaler = StandardScaler()

y_train_scaled = target_scaler.fit_transform(
    y_train.to_numpy().reshape(-1, 1)
)

y_val_scaled = target_scaler.transform(
    y_val.to_numpy().reshape(-1, 1)
)

y_test_scaled = target_scaler.transform(
    y_test.to_numpy().reshape(-1, 1)
)

# ---------------------------------
# 11. Save preprocessing objects
# ---------------------------------

joblib.dump(
    preprocessor,
    "models/preprocessor.pkl"
)

joblib.dump(
    target_scaler,
    "models/target_scaler.pkl"
)

# ---------------------------------
# 12. Save processed datasets
# ---------------------------------

processed_data = {
    "X_train": X_train_processed,
    "X_val": X_val_processed,
    "X_test": X_test_processed,
    "y_train": y_train_scaled,
    "y_val": y_val_scaled,
    "y_test": y_test_scaled
}

for name, data in processed_data.items():
    np.save(
        f"data/processed/{name}.npy",
        data
    )

# Save original target values for evaluation
np.save(
    "data/processed/y_test_original.npy",
    y_test.to_numpy()
)

print("\nPreprocessing completed successfully!")

print("X_train shape:", X_train_processed.shape)
print("X_val shape:", X_val_processed.shape)
print("X_test shape:", X_test_processed.shape)

print("\nSaved preprocessing objects!")
