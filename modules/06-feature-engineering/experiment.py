"""Compare feature selection and extraction."""
from functools import partial

from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def compare(seed=42):
    X, y = make_classification(n_samples=600, n_features=30, n_informative=5,
                               n_redundant=0, random_state=seed)
    score = partial(mutual_info_classif, random_state=seed)
    steps = {"all features": [], "selected": [SelectKBest(score, k=8)],
             "pca": [PCA(n_components=8)]}
    return {name: cross_val_score(
        make_pipeline(StandardScaler(), *extra, LogisticRegression()),
        X, y, cv=5).mean() for name, extra in steps.items()}


if __name__ == "__main__":
    for name, value in compare().items():
        print(f"{name:13s} accuracy={value:.3f}")
