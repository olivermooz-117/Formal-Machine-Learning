from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("experiment.py")))


def test_ensembles_beat_single_tree():
    s = mod["compare"]()
    assert s["forest"] > s["tree"] and s["xgboost"] > s["tree"]
