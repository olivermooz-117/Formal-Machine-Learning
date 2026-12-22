from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("experiment.py")))


def test_linear_matches_sklearn():
    _, ours, theirs = mod["compare_regression"]()
    np.testing.assert_allclose(ours, theirs)


def test_logistic_agrees_with_sklearn():
    _, ours, theirs = mod["compare_classification"]()
    assert np.mean(ours == theirs) >= 0.95
