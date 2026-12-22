from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("assignment.py")))


def test_assign_clusters():
    X, c = np.array([[0.0], [9.0], [1.0]]), np.array([[0.0], [10.0]])
    np.testing.assert_array_equal(mod["assign_clusters"](X, c), [0, 1, 0])


def test_update_centres():
    X = np.array([[0.0], [2.0], [10.0]])
    np.testing.assert_allclose(
        mod["update_centres"](X, np.array([0, 0, 1]), 2), [[1.0], [10.0]])


def test_explained_variance_ratio():
    X = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    np.testing.assert_allclose(mod["explained_variance_ratio"](X), [0.8, 0.2])
