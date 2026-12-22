from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("assignment.py")))


def test_l2_penalty():
    assert mod["l2_penalty"](np.array([1.0, -2.0]), 0.5) == 2.5


def test_ridge_fit():
    np.testing.assert_allclose(
        mod["ridge_fit"](np.eye(2), np.array([2.0, 4.0]), 1.0), [1, 2])


def test_soft_threshold():
    np.testing.assert_allclose(
        mod["soft_threshold"](np.array([3.0, -0.5, -2.0]), 1.0), [2, 0, -1])
