import numpy as np
from data import load_data, select_features
from pso import PSO
from clustering import assign_clusters
from evaluation import evaluate_clustering
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = load_data("Mall_Customers.csv")
X_scaled, scaler, X_original = select_features(df)

k = 3
pso = PSO(X=X_original, k=k, n_particles=60, n_iterations=120)
best_centroids, best_score = pso.optimize()
best_centroids_original = scaler.inverse_transform(best_centroids)

labels = assign_clusters(X_original, best_centroids)

final_score = evaluate_clustering(X_original, labels)
# print("Centroids:\n", best_centroids)
print("\n===========================")
print("🏆 FINAL RESULT")
print("===========================")
print(f"Best k: {k}")
print(f"PSO Silhouette Score: {final_score:.4f}")

# print("Centroids:\n", best_centroids)





# KMEANS
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans_labels = kmeans.fit_predict(X_original)

kmeans_score = evaluate_clustering(X_original, kmeans_labels)

print("\nKMeans Silhouette Score:", round(kmeans_score, 4))

print("\n===========================")
print("📊 COMPARISON")
print("===========================")
print(f"PSO Score: {final_score:.4f}")
print(f"KMeans Score: {kmeans_score:.4f}")

plt.figure(figsize=(14, 6))

# PSO Plot
plt.subplot(1, 2, 1)

plt.scatter(X_original[:, 0], X_original[:, 1], c=labels, cmap='viridis', s=50)

plt.scatter(
    best_centroids_original[:, 0],
    best_centroids_original[:, 1],
    c='red',
    marker='X',
    s=200
)


plt.title("PSO Clustering")
plt.xlabel("Income")
plt.ylabel("Spending Score")


# KMeans Plot
plt.subplot(1, 2, 2)

plt.scatter(X_original[:, 0], X_original[:, 1], c=kmeans_labels, cmap='viridis', s=50)

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    c='red',
    marker='X',
    s=200
)

plt.title("KMeans Clustering")
plt.xlabel("Income")
plt.ylabel("Spending Score")

plt.tight_layout()
plt.show()