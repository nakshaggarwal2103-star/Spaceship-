import numpy as np
import pandas as pd

from src.features import build_features


def _fake_data(n_train=60, n_test=20, seed=0):
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    ids = [f"{i // 2 + 1:04d}_{i % 2 + 1:02d}" for i in range(n)]
    df = pd.DataFrame(
        {
            "PassengerId": ids,
            "HomePlanet": rng.choice(["Earth", "Europa", "Mars", None], n),
            "CryoSleep": rng.choice([True, False, None], n),
            "Cabin": [f"{rng.choice(list('ABCDEFG'))}/{rng.integers(0, 50)}/{rng.choice(list('PS'))}" for _ in range(n)],
            "Destination": rng.choice(["TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22"], n),
            "Age": rng.integers(1, 70, n).astype(float),
            "VIP": rng.choice([True, False, None], n),
            "RoomService": rng.choice([0.0, 50.0, np.nan], n),
            "FoodCourt": rng.choice([0.0, 300.0, np.nan], n),
            "ShoppingMall": rng.choice([0.0, 20.0, np.nan], n),
            "Spa": rng.choice([0.0, 120.0, np.nan], n),
            "VRDeck": rng.choice([0.0, 80.0, np.nan], n),
            "Name": [f"First{i} Fam{i % 7}" for i in range(n)],
        }
    )
    train = df.iloc[:n_train].copy()
    train["Transported"] = rng.choice([True, False], n_train)
    test = df.iloc[n_train:].reset_index(drop=True)
    return train, test


def test_shapes_and_no_missing_values():
    train, test = _fake_data()
    X, y, X_test, test_ids, cat_mask = build_features(train, test)
    assert len(X) == len(y) == len(train)
    assert len(X_test) == len(test) == len(test_ids)
    assert list(X.columns) == list(X_test.columns)
    assert len(cat_mask) == X.shape[1]
    assert not X.drop(columns=["GroupCryo"]).isna().any().any()


def test_cryosleep_passengers_have_zero_spend():
    train, test = _fake_data()
    X, *_ = build_features(train, test)
    asleep_code = X.loc[X["TotalSpend"] == 0, "NoSpend"]
    assert (asleep_code == 1).all()


def test_inputs_not_mutated():
    train, test = _fake_data()
    cols_before = list(train.columns)
    build_features(train, test)
    assert list(train.columns) == cols_before
