from sklearn.metrics import silhouette_score


def evaluate_clustering(X, labels, sample=False):
    if sample:
        return silhouette_score(X, labels, sample_size=200)

    return silhouette_score(X, labels)   