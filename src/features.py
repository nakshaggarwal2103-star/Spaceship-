"""Feature engineering for the Spaceship Titanic dataset.

Train and test are processed together so that both get identical
transformations (same category codes, same group statistics).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
CAT_COLS = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side"]


def _group_mode(s: pd.Series):
    """Most common non-null value in a group, or NaN if the group is all null."""
    return s.mode().iloc[0] if s.notna().any() else np.nan


def build_features(train: pd.DataFrame, test: pd.DataFrame):
    """Return (X, y, X_test, test_ids, cat_mask)."""
    train = train.copy()
    test = test.copy()
    train["is_train"] = 1
    test["is_train"] = 0
    df = pd.concat([train, test], ignore_index=True)

    # --- Group features (PassengerId = gggg_pp) ---
    df["Group"] = df["PassengerId"].str.split("_").str[0]
    df["GroupSize"] = df.groupby("Group")["PassengerId"].transform("count")

    # --- Cabin -> Deck / CabinNum / Side ---
    df[["Deck", "CabinNum", "Side"]] = df["Cabin"].str.split("/", expand=True)
    df["CabinNum"] = pd.to_numeric(df["CabinNum"])

    # Passengers travelling together usually share planet, deck and side
    for c in ["HomePlanet", "Deck", "Side"]:
        df[c] = df[c].fillna(df.groupby("Group")[c].transform(_group_mode))

    # --- Family features ---
    df["Surname"] = df["Name"].str.split().str[-1]
    df["FamilySize"] = df.groupby("Surname")["PassengerId"].transform("count").fillna(1)

    # --- Spending logic: CryoSleep passengers cannot spend money ---
    df.loc[df[SPEND_COLS].fillna(0).sum(axis=1) > 0, "CryoSleep"] = False
    for c in SPEND_COLS:
        df.loc[df["CryoSleep"] == True, c] = 0  # noqa: E712
        df[c] = df[c].fillna(0)
    df["TotalSpend"] = df[SPEND_COLS].sum(axis=1)
    df["NoSpend"] = (df["TotalSpend"] == 0).astype(int)
    df["LogSpend"] = np.log1p(df["TotalSpend"])

    # Share of the travelling group that is in cryosleep
    cryo_num = df["CryoSleep"].map({True: 1, False: 0})
    df["GroupCryo"] = cryo_num.groupby(df["Group"]).transform("mean")

    # --- Numeric imputation ---
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["CabinNum"] = df["CabinNum"].fillna(df["CabinNum"].median())
    df["AgeGroup"] = pd.cut(
        df["Age"], [0, 12, 18, 30, 50, 100], labels=False, include_lowest=True
    )

    # --- Encode categoricals (missing values become their own category) ---
    for c in CAT_COLS:
        df[c] = pd.factorize(df[c].astype(str))[0]

    df = df.drop(columns=["Name", "Cabin", "Group", "Surname"])

    train_df = df[df["is_train"] == 1].drop(columns=["is_train"])
    test_df = df[df["is_train"] == 0].drop(columns=["is_train", "Transported"])

    y = train_df["Transported"].astype(int)
    X = train_df.drop(columns=["Transported", "PassengerId"])
    X_test = test_df.drop(columns=["PassengerId"])
    cat_mask = [c in CAT_COLS for c in X.columns]

    return X, y, X_test, test_df["PassengerId"].values, cat_mask
