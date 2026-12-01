
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler

# Create output folder
os.makedirs("outputs", exist_ok=True)

# =================================
# 1. LOAD DATASET
# =================================

df = pd.read_csv(r"C:\Users\range\Downloads\archive (58)\Mall_Customers.csv")

print("Dataset Loaded Successfully!")
print(df.head())

# =================================
# 2. DATASET INFORMATION
# =================================

print("\nShape:", df.shape)

print("\nColumns:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

# =================================
# 3. MISSING VALUE ANALYSIS
# =================================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nMissing Value Percentage:")
print((df.isnull().sum() / len(df)) * 100)

# Handle missing values
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# =================================
# 4. DUPLICATE REMOVAL
# =================================

print("\nDuplicates:", df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("After removing duplicates:", df.shape)

# =================================
# 5. STATISTICAL ANALYSIS
# =================================

print("\nStatistical Summary:")
print(df.describe())

# =================================
# 6. GENDER ANALYSIS
# =================================

print("\nGender Distribution:")
print(df["Gender"].value_counts())

plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="Gender")

plt.title("Customer Gender Distribution")
plt.savefig("outputs/gender_distribution.png")
plt.show()

# =================================
# 7. AGE DISTRIBUTION
# =================================

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Age"],
    bins=20,
    kde=True
)

plt.title("Customer Age Distribution")
plt.savefig("outputs/age_distribution.png")
plt.show()

# =================================
# 8. INCOME DISTRIBUTION
# =================================

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Annual Income (k$)"],
    kde=True
)

plt.title("Annual Income Distribution")
plt.savefig("outputs/income_distribution.png")
plt.show()

# =================================
# 9. SPENDING SCORE DISTRIBUTION
# =================================

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Spending Score (1-100)"],
    kde=True
)

plt.title("Spending Score Distribution")
plt.savefig("outputs/spending_distribution.png")
plt.show()

# =================================
# 10. CORRELATION ANALYSIS
# =================================

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(8, 6))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")
plt.savefig("outputs/correlation_heatmap.png")
plt.show()

# =================================
# 11. OUTLIER DETECTION
# =================================

features = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

plt.figure(figsize=(12, 5))

for i, col in enumerate(features, 1):

    plt.subplot(1, 3, i)

    sns.boxplot(y=df[col])

    plt.title(col)

plt.tight_layout()
plt.savefig("outputs/outlier_analysis.png")
plt.show()

# =================================
# 12. FEATURE SELECTION
# =================================

X = df[
    [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]

print("\nSelected Features:")
print(X.head())

# =================================
# 13. FEATURE SCALING
# =================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

scaled_df = pd.DataFrame(
    X_scaled,
    columns=X.columns,
    index=X.index
)

print("\nScaled Data:")
print(scaled_df.head())

# =================================
# 14. SAVE CLEANED DATA
# =================================

df.to_csv(
    "outputs/cleaned_customers.csv",
    index=False
)

scaled_df.to_csv(
    "outputs/scaled_customers.csv",
    index=False
)

print("\nPreprocessing Completed Successfully!")
