"""Leakage-safe preprocessing of a small synthetic dataset."""
import numpy as np
import pandas as pd


def make_data(n=100, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "city": rng.choice(["Nairobi", " nairobi", "Mombasa", "Kisumu"], n),
        "income": rng.lognormal(10, 0.5, n),
    })
    df.loc[rng.choice(n, 10, replace=False), "income"] = np.nan
    return df


def clean(df):
    out = df.assign(city=df["city"].str.strip().str.title())
    return out.drop_duplicates().reset_index(drop=True)


def split(df, test_size=0.2, seed=42):
    test = df.sample(frac=test_size, random_state=seed)
    return df.drop(test.index), test


def fit(train):
    income = train["income"].fillna(train["income"].median())
    return {"median": train["income"].median(), "mean": income.mean(),
            "std": income.std(ddof=0),
            "cities": sorted(train["city"].unique())}


def transform(df, p):
    income = df["income"].fillna(p["median"])
    out = pd.DataFrame({"income": (income - p["mean"]) / p["std"]})
    for city in p["cities"]:
        out[f"city_{city}"] = (df["city"] == city).astype(int)
    return out


if __name__ == "__main__":
    train, test = split(clean(make_data()))
    params = fit(train)
    for name, part in [("train", train), ("test", test)]:
        result = transform(part, params)
        print(f"{name}: shape={result.shape} "
              f"income mean={result['income'].mean():.3f}")
