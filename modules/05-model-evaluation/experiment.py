"""Why accuracy misleads on imbalanced data."""
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METRICS = ["accuracy", "precision", "recall", "f1"]


def evaluate(seed=42):
    X, y = make_classification(n_samples=1000, weights=[0.9], n_informative=4,
                               random_state=seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression()),
    }
    scoring = {m: m for m in METRICS}
    scoring["precision"] = make_scorer(precision_score, zero_division=0)
    results = {}
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=scoring)
        results[name] = {m: float(scores[f"test_{m}"].mean()) for m in METRICS}
    return results


if __name__ == "__main__":
    for name, scores in evaluate().items():
        print(name, {m: round(v, 3) for m, v in scores.items()})
