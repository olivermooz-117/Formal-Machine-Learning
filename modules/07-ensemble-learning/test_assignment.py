from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("assignment.py")))


def test_bootstrap_sample():
    X, y = np.arange(20).reshape(10, 2), np.arange(10)
    Xs, ys = mod["bootstrap_sample"](X, y, np.random.default_rng(0))
    assert Xs.shape == X.shape
    np.testing.assert_array_equal(Xs, X[ys])


def test_majority_vote():
    votes = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 1], [1, 1, 0]])
    np.testing.assert_array_equal(mod["majority_vote"](votes), [1, 0, 0])


def test_boosting_step():
    np.testing.assert_allclose(
        mod["boosting_step"](np.array([1.0]), np.array([2.0]), 0.1), [1.2])
