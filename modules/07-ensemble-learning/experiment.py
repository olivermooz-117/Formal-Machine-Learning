"""Single tree vs random forest vs XGBoost."""
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def compare(seed=42):
    X, y = make_classification(n_samples=800, n_features=20, n_informative=8,
                               flip_y=0.05, random_state=seed)
    models = {
        "tree": DecisionTreeClassifier(random_state=seed),
        "forest": RandomForestClassifier(n_estimators=200, random_state=seed),
        "xgboost": XGBClassifier(n_estimators=100, max_depth=3,
                                 learning_rate=0.1, random_state=seed, n_jobs=1),
    }
    return {n: cross_val_score(m, X, y, cv=5).mean() for n, m in models.items()}


if __name__ == "__main__":
    for name, value in compare().items():
        print(f"{name:8s} accuracy={value:.3f}")
