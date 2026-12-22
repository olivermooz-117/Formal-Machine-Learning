from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

mod = run_path(str(Path(__file__).with_name("assignment.py")))


def test_sigmoid():
    np.testing.assert_allclose(
        mod["sigmoid"](np.array([0.0, np.log(3)])), [0.5, 0.75])


def test_log_loss():
    loss = mod["log_loss"](np.array([1, 0]), np.array([0.5, 0.5]))
    assert loss == pytest.approx(np.log(2))
    assert np.isfinite(mod["log_loss"](np.array([1]), np.array([0.0])))


def test_knn_predict():
    X = np.array([[0.0], [0.1], [0.2], [5.0], [5.1]])
    y = np.array([0, 0, 0, 1, 1])
    assert mod["knn_predict"](X, y, np.array([0.05])) == 0
    assert mod["knn_predict"](X, y, np.array([4.9])) == 1
