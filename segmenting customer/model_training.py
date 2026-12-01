
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ==========================================
# 1. CREATE OUTPUT FOLDER
# ==========================================

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ==========================================
# 2. LOAD CLEANED DATASET
# ==========================================

df = pd.read_csv("outputs/cleaned_customers.csv")

print("Dataset Loaded Successfully!")

print(df.head())

# ==========================================
# 3. FEATURE SELECTION
# ==========================================

X = df[
    [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]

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

for k in range(1, 11):

    model = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    wcss.append(model.inertia_)

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    wcss,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")

plt.title("Elbow Method")

plt.savefig("outputs/elbow_method.png")

plt.show()

# ==========================================
# 6. SILHOUETTE SCORE ANALYSIS
# ==========================================

silhouette_scores = []

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels
    )

    silhouette_scores.append(score)

    print(
        f"K = {k}, Silhouette Score = {score:.4f}"
    )

# Plot silhouette scores

plt.figure(figsize=(8, 5))

plt.plot(
    range(2, 11),
    silhouette_scores,
    marker="o"
)

plt.xlabel("Number of Clusters")

plt.ylabel("Silhouette Score")

plt.title("Silhouette Score Analysis")

plt.savefig("outputs/silhouette_analysis.png")

plt.show()

# ==========================================
# 7. FINAL MODEL TRAINING
# ==========================================

# Starting with 5 clusters based on
# the classic Mall Customers dataset.

optimal_k = 5

kmeans = KMeans(
    n_clusters=optimal_k,
    init="k-means++",
    max_iter=300,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

print("\nModel Training Completed!")

# ==========================================
# 8. MODEL EVALUATION
# ==========================================

score = silhouette_score(
    X_scaled,
    clusters
)

print("\nSilhouette Score:", round(score, 4))

print("\nCluster Counts:")

print(df["Cluster"].value_counts().sort_index())

# ==========================================
# 9. VISUALIZE CUSTOMER SEGMENTS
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

centers = scaler.inverse_transform(
    kmeans.cluster_centers_
)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    s=250,
    color="red",
    label="Centroids"
)

plt.title("Customer Segmentation Using K-Means")

plt.xlabel("Annual Income (k$)")

plt.ylabel("Spending Score")

plt.legend()

plt.savefig("outputs/customer_segments.png")

plt.show()

# ==========================================
# 10. CLUSTER ANALYSIS
# ==========================================

cluster_analysis = df.groupby("Cluster").agg({
    "Annual Income (k$)": "mean",
    "Spending Score (1-100)": "mean",
    "CustomerID": "count"
}).rename(
    columns={"CustomerID": "Customer Count"}
).round(2)

print("\nCluster Analysis:")

print(cluster_analysis)

cluster_analysis.to_csv(
    "outputs/cluster_analysis.csv"
)

# ==========================================
# 11. CUSTOMER SEGMENT LABELS
# ==========================================

def assign_segment(row):

    income = row["Annual Income (k$)"]
    spending = row["Spending Score (1-100)"]

    if income >= 70 and spending >= 60:
        return "Premium Customers"

    elif income >= 70 and spending < 40:
        return "Conservative Customers"

    elif income < 40 and spending >= 60:
        return "High Spending Budget Customers"

    elif income < 40 and spending < 40:
        return "Low Value Customers"

    else:
        return "Average Customers"


# Labels are illustrative business rules,
# independent of the K-Means cluster IDs.

df["Customer Segment"] = df.apply(
    assign_segment,
    axis=1
)

# ==========================================
# 12. SAVE MODEL
# ==========================================

joblib.dump(
    kmeans,
    "models/kmeans_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

# ==========================================
# 13. SAVE FINAL DATASET
# ==========================================

df.to_csv(
    "outputs/final_customer_segments.csv",
    index=False
)

print("\nModel Saved Successfully!")

print("\nAll Results Saved!")

print("\nCUSTOMER SEGMENTATION COMPLETED!")
