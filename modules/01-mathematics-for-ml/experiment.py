"""Linear regression: least squares vs gradient descent."""
import numpy as np


def make_data(n=200, seed=42):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = X @ np.array([2.0, 3.0]) + rng.normal(scale=0.5, size=n)
    return X, y


def mse(X, y, w):
    return float(np.mean((X @ w - y) ** 2))


def least_squares(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def gradient_descent(X, y, lr=0.1, steps=500):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        w -= lr * (2 / len(y)) * X.T @ (X @ w - y)
    return w


if __name__ == "__main__":
    X, y = make_data()
    for name, fit in [("least squares", least_squares),
                      ("gradient descent", gradient_descent)]:
        w = fit(X, y)
        print(f"{name:17s} w={w.round(4)} mse={mse(X, y, w):.4f}")
