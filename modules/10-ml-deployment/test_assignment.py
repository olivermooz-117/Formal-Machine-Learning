from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("assignment.py")))


def test_validate_features():
    check = mod["validate_features"]
    assert check([1, 2.5], 2)
    assert not any(check(x, 2) for x in ([1], [1, "a"], [1, True], [1, float("nan")], None))


def test_save_and_load(tmp_path):
    mod["save_model"]({"w": [1, 2]}, tmp_path / "m.joblib")
    assert mod["load_model"](tmp_path / "m.joblib") == {"w": [1, 2]}
