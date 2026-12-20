# Spaceship Titanic: Predicting Transported Passengers

Machine learning solution for the Kaggle competition
[Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic).
The task is binary classification: predict whether a passenger was transported to another
dimension (`Transported`) using their travel and onboard-spending records.

## Approach

1. **Combine train and test** before preprocessing, so both get identical transformations.
2. **Feature engineering**
   - `Group` and `GroupSize` from `PassengerId` (format `gggg_pp`)
   - `Cabin` split into `Deck`, `CabinNum`, `Side`
   - Missing `HomePlanet`, `Deck`, `Side` filled from other members of the same group
   - `FamilySize` from the surname
   - Domain rule: passengers in **CryoSleep cannot spend**, and anyone who spent is not in
     cryosleep; used to fix inconsistent or missing values
   - `TotalSpend`, `LogSpend`, `NoSpend`, `AgeGroup`, `GroupCryo` (share of the group in cryosleep)
3. **Model:** `HistGradientBoostingClassifier` (handles categoricals natively), evaluated with
   stratified 5-fold cross-validation.

## Results (from the exploration notebook)

| Model | 5-fold CV accuracy |
|---|---|
| HistGradientBoosting (baseline features) | 0.8135 ± 0.0054 |
| LightGBM | 0.8067 |
| CatBoost | 0.8133 |
| Average ensemble of the three | 0.8135 |
| HistGradientBoosting (+ group/family features) | 0.8127 ± 0.0037 |

**Takeaway:** all models land around 0.81. The ensemble did not beat the single model, which
suggests the tree models make very similar errors, and differences of about 0.001 are inside the
cross-validation noise (std about 0.005).

## Project structure

```
spaceship-titanic/
├── src/
│   ├── features.py     # feature engineering
│   └── train.py        # CV, training, writes submission.csv
├── tests/
│   └── test_features.py
├── notebooks/
│   └── spaceship_titanic_exploration.ipynb   # original exploration and experiments
├── data/               # put train.csv / test.csv here (not committed)
├── outputs/            # submission.csv is written here
└── requirements.txt
```

## How to run

```bash
git clone <your-repo-url>
cd spaceship-titanic
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. download train.csv and test.csv from Kaggle into data/
# 2. train and create predictions
python -m src.train --data-dir data --out outputs/submission.csv

# optional: run the tests
python -m pytest
```

## Possible improvements

- Hyperparameter tuning (e.g. Optuna) instead of adding more similar models
- Impute `CabinNum` from deck and group rather than the global median
- Set `CryoSleep` to `True` for zero-spend passengers with a missing value
- Blend models that differ more (different features or seeds)
