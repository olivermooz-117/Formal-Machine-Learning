import numpy as np
import pytest
from assignment import numerical_gradient, posterior, project


def test_project():
    np.testing.assert_allclose(
        project(np.array([2.0, 3.0]), np.array([4.0, 0.0])), [2.0, 0.0])


def test_numerical_gradient():
    x = np.array([1.0, -2.0])
    np.testing.assert_allclose(
        numerical_gradient(lambda v: np.sum(v ** 2), x), 2 * x, atol=1e-6)


def test_posterior():
    assert posterior(0.01, 0.99, 0.05) == pytest.approx(1 / 6)
