from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("assignment.py")))


def test_log_transform():
    np.testing.assert_allclose(
        mod["log_transform"](np.array([0.0, np.e - 1])), [0, 1])


def test_variance_filter():
    X = np.array([[1.0, 0.0], [1.0, 10.0]])
    np.testing.assert_allclose(mod["variance_filter"](X, 0.1), [[0], [10]])


def test_add_interaction():
    X = np.array([[2.0, 3.0]])
    np.testing.assert_allclose(mod["add_interaction"](X, 0, 1), [[2, 3, 6]])
