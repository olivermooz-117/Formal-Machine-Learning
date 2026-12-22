from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("experiment.py")))


def test_perceptron_learns_and_but_not_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    assert np.mean(mod["perceptron"](X, [0, 0, 0, 1]) == [0, 0, 0, 1]) == 1
    assert np.mean(mod["perceptron"](X, [0, 1, 1, 0]) == [0, 1, 1, 0]) < 1


def test_network_learns_moons():
    assert mod["train_network"]() > 0.9
