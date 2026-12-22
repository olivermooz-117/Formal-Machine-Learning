from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("experiment.py")))


def test_baseline_has_high_accuracy_but_no_recall():
    results = mod["evaluate"]()
    assert results["baseline"]["accuracy"] > 0.85
    assert results["baseline"]["recall"] == 0
    assert results["logistic"]["f1"] > results["baseline"]["f1"]
