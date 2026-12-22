from pathlib import Path
from runpy import run_path

import pytest

mod = run_path(str(Path(__file__).with_name("experiment.py")))


def test_pipeline_has_no_missing_values_and_scales_train():
    train, test = mod["split"](mod["clean"](mod["make_data"]()))
    params = mod["fit"](train)
    a, b = mod["transform"](train, params), mod["transform"](test, params)
    assert not a.isna().any().any() and not b.isna().any().any()
    assert a["income"].mean() == pytest.approx(0, abs=1e-9)
    assert list(a.columns) == list(b.columns)
