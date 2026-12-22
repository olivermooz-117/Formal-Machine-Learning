from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("experiment.py")))


def test_tuning_is_reproducible():
    first, second = mod["tune"](), mod["tune"]()
    assert first == second and first[2] > 0.6
