"""K-means from scratch, silhouette scores and PCA."""
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


def make_data(seed=42):
    return make_blobs(n_samples=300, centers=[[0, 0, 0], [6, 6, 0], [0, 6, 6]],
                      cluster_std=1.0, random_state=seed)


def kmeans(X, k, steps=100):
    centres = [X[0]]
    for _ in range(k - 1):  # farthest-point start
        dist = np.min([np.linalg.norm(X - c, axis=1) for c in centres], axis=0)
        centres.append(X[dist.argmax()])
    centres = np.array(centres)
    for _ in range(steps):
        labels = np.linalg.norm(X[:, None] - centres, axis=2).argmin(axis=1)
        new = np.array([X[labels == i].mean(axis=0) if np.any(labels == i)
                        else centres[i] for i in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return labels, centres


if __name__ == "__main__":
    X, _ = make_data()
    for k in range(2, 6):
        print(f"k={k} silhouette={silhouette_score(X, kmeans(X, k)[0]):.3f}")
    ratio = PCA(n_components=2).fit(X).explained_variance_ratio_
    print(f"variance kept by 2 components: {ratio.sum():.3f}")
