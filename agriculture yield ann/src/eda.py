
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/train.csv")

# Display dataset information
print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nUnique Values:")
for column in df.columns:
    print(column, ":", df[column].nunique())

#-----------------------------------------------------------------
plt.figure(figsize=(12, 6))

df["Crop"].value_counts().plot(
    kind="bar",
    color="green"
)

plt.title("Crop Distribution")
plt.xlabel("Crop")
plt.ylabel("Number of Records")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(
    "outputs/crop_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
#-----------------------------------------------------------------
plt.figure(figsize=(8, 5))

sns.histplot(
    df["Yield"].dropna(),
    kde=True,
    bins=40
)

plt.title("Crop Yield Distribution")
plt.xlabel("Yield")
plt.ylabel("Frequency")

plt.savefig(
    "outputs/Crop_Yield_Distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
#----------------------------------------------------------------
plt.figure(figsize=(10, 7))

numeric_df = df.select_dtypes(
    include=np.number
)

correlation = numeric_df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Agriculture Dataset Correlation")
plt.tight_layout()
plt.savefig(
    "outputs/Agriculture_Dataset_Correlation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
#----------------------------------------------------------------
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Annual_Rainfall",
    y="Yield",
    alpha=0.5
)

plt.title("Rainfall vs Crop Yield")
plt.xlabel("Annual Rainfall")
plt.ylabel("Crop Yield")

plt.savefig(
    "outputs/Rainfall_vs_Crop_Yield.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
#---------------------------------------------------------------------
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Fertilizer",
    y="Yield",
    alpha=0.5
)

plt.title("Fertilizer vs Crop Yield")
plt.xlabel("Fertilizer Usage")
plt.ylabel("Crop Yield")

plt.savefig(
    "outputs/Fertilizer_vs_Crop_Yield.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
#----------------------------------------------------------------------
numeric_columns = [
    "Area",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide",
    "Yield"
]

plt.figure(figsize=(14, 8))

for i, column in enumerate(numeric_columns, 1):

    plt.subplot(2, 3, i)

    sns.boxplot(
        y=df[column],
        color="lightgreen"
    )

    plt.title(column)

plt.tight_layout()
plt.savefig(
    "outputs/crop.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

