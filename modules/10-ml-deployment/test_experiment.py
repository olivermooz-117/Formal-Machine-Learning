from pathlib import Path
from runpy import run_path

mod = run_path(str(Path(__file__).with_name("experiment.py")))


def test_api_predicts_and_validates(tmp_path):
    client = mod["create_app"](mod["train"](tmp_path / "m.joblib")).test_client()
    good = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    assert good.get_json() == {"prediction": 0}
    for bad in [{"features": [1]}, {"features": ["a", 1, 2, 3]}, [1, 2]]:
        assert client.post("/predict", json=bad).status_code == 400
