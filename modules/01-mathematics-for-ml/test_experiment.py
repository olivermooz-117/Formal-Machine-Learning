from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("experiment.py")))
gradient_descent = mod["gradient_descent"]
least_squares = mod["least_squares"]
make_data = mod["make_data"]


def test_gradient_descent_matches_least_squares():
    X, y = make_data()
    np.testing.assert_allclose(
        gradient_descent(X, y), least_squares(X, y), atol=1e-6)
