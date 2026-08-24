import numpy as np
from sklearn.metrics import silhouette_score


def evaluate_solution(X, particle, k):
    try:
        centers = particle.reshape(k, -1)

        distances = np.linalg.norm(X[:, np.newaxis] - centers, axis=2)
        labels = np.argmin(distances, axis=1)

        unique_labels = np.unique(labels)
        if len(unique_labels) < 2:
            return -1

        counts = np.bincount(labels)

        if np.any(counts < 2):
            return -1

        return silhouette_score(X, labels, sample_size=200)

    except:
        return -1
    


    