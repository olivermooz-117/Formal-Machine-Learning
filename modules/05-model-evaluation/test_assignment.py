from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("assignment.py")))


Y, P = np.array([1, 1, 1, 0, 0]), np.array([1, 0, 0, 1, 0])


def test_confusion_counts():
    assert tuple(mod["confusion_counts"](Y, P)) == (1, 1, 2, 1)


def test_precision_recall_f1():
    np.testing.assert_allclose(mod["precision_recall_f1"](Y, P), [0.5, 1 / 3, 0.4])
    assert tuple(mod["precision_recall_f1"](Y, np.zeros(5))) == (0, 0, 0)


def test_kfold_indices():
    folds = mod["kfold_indices"](10, 3)
    assert len(folds) == 3
    np.testing.assert_array_equal(np.concatenate(folds), np.arange(10))
