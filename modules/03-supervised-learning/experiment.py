"""From-scratch linear and logistic regression vs scikit-learn."""
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split


def add_bias(X):
    return np.column_stack([np.ones(len(X)), X])


def fit_linear(X, y):
    return np.linalg.lstsq(add_bias(X), y, rcond=None)[0]


def fit_logistic(X, y, lr=0.1, steps=2000):
    A = add_bias(X)
    w = np.zeros(A.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-A @ w))
        w -= lr * A.T @ (p - y) / len(y)
    return w


def compare_regression(seed=42):
    X, y = make_regression(n_samples=300, n_features=3, noise=10,
                           random_state=seed)
    Xa, Xb, ya, yb = train_test_split(X, y, random_state=seed)
    ours = add_bias(Xb) @ fit_linear(Xa, ya)
    theirs = LinearRegression().fit(Xa, ya).predict(Xb)
    return yb, ours, theirs


def compare_classification(seed=42):
    X, y = make_classification(n_samples=500, n_features=5, n_informative=3,
                               n_redundant=0, random_state=seed)
    Xa, Xb, ya, yb = train_test_split(X, y, stratify=y, random_state=seed)
    ours = (add_bias(Xb) @ fit_logistic(Xa, ya) >= 0).astype(int)
    theirs = LogisticRegression().fit(Xa, ya).predict(Xb)
    return yb, ours, theirs


if __name__ == "__main__":
    y, ours, theirs = compare_regression()
    for name, pred in [("ours", ours), ("sklearn", theirs)]:
        print(f"regression     {name:8s} mse={np.mean((pred - y) ** 2):.2f}")
    y, ours, theirs = compare_classification()
    for name, pred in [("ours", ours), ("sklearn", theirs)]:
        print(f"classification {name:8s} accuracy={np.mean(pred == y):.3f}")
