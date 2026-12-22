from pathlib import Path
from runpy import run_path

import numpy as np

mod = run_path(str(Path(__file__).with_name("experiment.py")))


def test_every_approach_beats_chance():
    assert all(v > 0.6 for v in mod["compare"]().values())
