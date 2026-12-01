
# ==========================================
# CUSTOMER SEGMENTATION USING K-MEANS
# ==========================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# ==========================================
# 1. LOAD DATASET
# ==========================================

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv(r"C:\Users\range\Downloads\archive (58)\Mall_Customers.csv")

print("\nDataset Loaded Successfully!")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Select features for clustering
X = df[
    [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]

print("\nSelected Features:")
print(X.head())

# Check missing values
X = X.dropna()

# ==========================================
# 3. EXPLORATORY DATA ANALYSIS
# ==========================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)"
)

plt.title("Customer Distribution")
plt.savefig("outputs/customer_distribution.png")
plt.show()

# ==========================================
# 4. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFeature Scaling Completed!")

# ==========================================
# 5. ELBOW METHOD
# ==========================================

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    wcss,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.savefig("outputs/elbow_method.png")
plt.show()

# ==========================================
# 6. TRAIN K-MEANS MODEL
# ==========================================

optimal_clusters = 5

model = KMeans(
    n_clusters=optimal_clusters,
    init="k-means++",
    random_state=42,
    n_init=10
)

clusters = model.fit_predict(X_scaled)

df.loc[X.index, "Cluster"] = clusters

print("\nK-Means Model Trained Successfully!")

# ==========================================
# 7. MODEL EVALUATION
# ==========================================

score = silhouette_score(X_scaled, clusters)

print("\nSilhouette Score:", round(score, 4))

print("\nCluster Distribution:")
print(df["Cluster"].value_counts().sort_index())

# ==========================================
# 8. CLUSTER VISUALIZATION
# ==========================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="viridis",
    s=100
)

plt.title("Customer Segmentation Using K-Means")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")

plt.savefig("outputs/customer_segments.png")
plt.show()

# ==========================================
# 9. CLUSTER ANALYSIS
# ==========================================

cluster_analysis = df.groupby("Cluster").agg({
    "Annual Income (k$)": "mean",
    "Spending Score (1-100)": "mean",
    "Age": "mean"
}).round(2)

print("\nCustomer Cluster Analysis:")
print(cluster_analysis)

# ==========================================
# 10. PCA VISUALIZATION
# ==========================================

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))

sns.scatterplot(
    x=X_pca[:, 0],
    y=X_pca[:, 1],
    hue=clusters,
    palette="viridis",
    s=100
)

plt.title("Customer Segmentation - PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.savefig("outputs/pca_visualization.png")
plt.show()

# ==========================================
# 11. SAVE RESULTS
# ==========================================

df.to_csv(
    "outputs/customer_segments.csv",
    index=False
)

cluster_analysis.to_csv(
    "outputs/cluster_analysis.csv"
)

print("\nResults Saved Successfully!")

print("\nCUSTOMER SEGMENTATION PROJECT COMPLETED!")
