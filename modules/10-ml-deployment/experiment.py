"""Train, save and serve a classifier."""
import math
from pathlib import Path

import joblib
from flask import Flask, jsonify, request
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def train(path):
    X, y = load_iris(return_X_y=True)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    joblib.dump(model, path)
    return path


def create_app(path):
    app = Flask(__name__)
    model = joblib.load(path)

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        x = body.get("features") if isinstance(body, dict) else None
        if not (isinstance(x, list) and len(x) == 4 and all(
                type(v) in (int, float) and math.isfinite(v) for v in x)):
            return jsonify(error="features must be a list of 4 numbers"), 400
        return jsonify(prediction=int(model.predict([x])[0]))

    return app


if __name__ == "__main__":
    create_app(train(Path(__file__).with_name("model.joblib"))).run()
