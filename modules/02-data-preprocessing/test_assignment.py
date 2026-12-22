from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("assignment.py")))


def test_impute_median():
    train, test = mod["impute_median"](
        np.array([1.0, np.nan, 3.0, 8.0]), np.array([np.nan, 100.0]))
    np.testing.assert_allclose(train, [1, 3, 3, 8])
    np.testing.assert_allclose(test, [3, 100])


def test_min_max_scale():
    train, test = mod["min_max_scale"](
        np.array([0.0, 5.0, 10.0]), np.array([20.0]))
    np.testing.assert_allclose(train, [0, 0.5, 1])
    np.testing.assert_allclose(test, [2])


def test_one_hot():
    np.testing.assert_array_equal(
        mod["one_hot"](["b", "z"], ["a", "b"]), [[0, 1], [0, 0]])
