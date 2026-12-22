from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("experiment.py")))


def test_kmeans_recovers_three_blobs():
    X, y = mod["make_data"]()
    labels, _ = mod["kmeans"](X, 3)
    purity = sum(np.bincount(y[labels == i]).max() for i in range(3)) / len(y)
    assert purity > 0.95
