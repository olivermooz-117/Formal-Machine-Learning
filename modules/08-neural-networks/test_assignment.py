from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("assignment.py")))


def test_relu():
    np.testing.assert_allclose(mod["relu"](np.array([-1.0, 2.0])), [0, 2])


def test_softmax():
    np.testing.assert_allclose(mod["softmax"](np.array([1000.0, 1000.0])), [0.5, 0.5])


def test_neuron_gradient():
    np.testing.assert_allclose(
        mod["neuron_gradient"](np.array([1.0, 2.0]), np.array([1.0, 1.0]), 1.0),
        [2, 4])
