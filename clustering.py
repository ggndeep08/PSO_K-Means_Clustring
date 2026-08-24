import numpy as np


def assign_clusters(X, centroids):
    distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)

    labels = np.argmin(distances, axis=1)

    return labels