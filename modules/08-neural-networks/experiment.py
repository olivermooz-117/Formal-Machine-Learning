"""A perceptron's limit and a small PyTorch network."""
import numpy as np
import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from torch import nn


def perceptron(X, y, epochs=50, lr=0.1):
    A = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(A.shape[1])
    for _ in range(epochs):
        for row, target in zip(A, y):
            w += lr * (target - int(row @ w > 0)) * row
    return (A @ w > 0).astype(int)


def train_network(seed=42, epochs=500):
    torch.manual_seed(seed)
    X, y = make_moons(n_samples=400, noise=0.15, random_state=seed)
    Xa, Xb, ya, yb = [torch.tensor(a, dtype=torch.float32) for a in
                      train_test_split(X, y, random_state=seed)]
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(epochs):
        optimiser.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(
            model(Xa).squeeze(1), ya).backward()
        optimiser.step()
    with torch.no_grad():
        return ((model(Xb).squeeze(1) > 0) == yb).float().mean().item()


if __name__ == "__main__":
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    for name, y in [("AND", [0, 0, 0, 1]), ("XOR", [0, 1, 1, 0])]:
        print(name, "perceptron accuracy:", np.mean(perceptron(X, y) == y))
    print(f"network test accuracy: {train_network():.3f}")
