import numpy as np
from experiment import gradient_descent, least_squares, make_data


def test_gradient_descent_matches_least_squares():
    X, y = make_data()
    np.testing.assert_allclose(
        gradient_descent(X, y), least_squares(X, y), atol=1e-6)
