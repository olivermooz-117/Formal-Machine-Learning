"""Module 01 exercises."""
import numpy as np


def project(b, a):
    """Return the projection of vector b onto nonzero vector a."""
    return np.dot(a, b) / np.dot(a, a) * a


def numerical_gradient(f, x, h=1e-5):
    """Central-difference gradient of scalar f at 1-D float array x."""
    grad = np.zeros_like(x)
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = h
        grad[i] = (f(x + step) - f(x - step)) / (2 * h)
    return grad


def posterior(prior, sensitivity, false_positive_rate):
    """Return P(condition | positive test)."""
    true_positive = sensitivity * prior
    false_positive = false_positive_rate * (1 - prior)
    return true_positive / (true_positive + false_positive)
