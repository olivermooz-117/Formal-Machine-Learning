"""Grid search over regularisation strength."""
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def tune(seed=42):
    X, y = make_classification(n_samples=400, n_features=50, n_informative=5,
                               n_redundant=0, random_state=seed)
    Xa, Xb, ya, yb = train_test_split(X, y, stratify=y, random_state=seed)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    search = GridSearchCV(
        pipe, {"logisticregression__alpha": [1000, 100, 10, 1, 0.1]}, cv=5)
    search.fit(Xa, ya)
    return search.best_params_, search.best_score_, search.score(Xb, yb)


if __name__ == "__main__":
    params, cv_score, test_score = tune()
    print(params, f"cv={cv_score:.3f} test={test_score:.3f}")
