"""Train a gradient boosting model and write a Kaggle submission.

Usage:
    python -m src.train --data-dir data --out outputs/submission.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.features import build_features

SEED = 42


def make_model(cat_mask) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_depth=6,
        categorical_features=cat_mask,
        random_state=SEED,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="folder with train.csv and test.csv")
    parser.add_argument("--out", default="outputs/submission.csv", help="where to write predictions")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")

    X, y, X_test, test_ids, cat_mask = build_features(train, test)
    print(f"Train features: {X.shape} | Test features: {X_test.shape}")

    model = make_model(cat_mask)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print(f"5-fold CV accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")

    model.fit(X, y)
    preds = model.predict(X_test).astype(bool)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"PassengerId": test_ids, "Transported": preds}).to_csv(out, index=False)
    print(f"Saved {len(preds)} predictions to {out}")


if __name__ == "__main__":
    main()
