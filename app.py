"""
train_model.py
--------------
Loads the processed car dataset, encodes categorical features,
trains a KNN regression model (best performer from notebook EDA),
evaluates it, and persists the model to disk.

Usage:
    python src/train_model.py
"""

import os
import pickle
import logging

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths  (relative to project root)
# ---------------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "car_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "final_model.pkl")

# ---------------------------------------------------------------------------
# Encoding maps  (single source-of-truth used by train & predict)
# ---------------------------------------------------------------------------
INSURANCE_MAP = {
    "Comprehensive":          0,
    "Third Party insurance":  1,
    "Zero Dep":               2,
    "Not Available":          3,
    "Third Party":            4,
}

FUEL_MAP = {
    "Petrol": 0,
    "Diesel": 1,
    "CNG":    2,
}

OWNERSHIP_MAP = {
    "First Owner":  1,
    "Second Owner": 2,
    "Third Owner":  3,
    "Fourth Owner": 4,
    "Fifth Owner":  5,
}

TRANSMISSION_MAP = {
    "Manual":    0,
    "Automatic": 1,
}

FEATURE_COLS = [
    "insurance_validity",
    "fuel_type",
    "kms_driven",
    "ownsership",
    "transmission",
]
TARGET_COL = "price(in lakhs)"


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    """Load raw CSV and return a DataFrame."""
    logger.info("Loading data from %s", path)
    df = pd.read_csv(path)
    logger.info("Dataset shape: %s", df.shape)
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply label-encoding to categorical columns and drop rows with
    values not covered by the encoding maps (unknown categories).
    """
    df = df.copy()

    df["insurance_validity"] = df["insurance_validity"].map(INSURANCE_MAP)
    df["fuel_type"]          = df["fuel_type"].map(FUEL_MAP)
    df["ownsership"]         = df["ownsership"].map(OWNERSHIP_MAP)
    df["transmission"]       = df["transmission"].map(TRANSMISSION_MAP)

    # Drop rows where mapping returned NaN (unseen categories)
    before = len(df)
    df.dropna(subset=FEATURE_COLS + [TARGET_COL], inplace=True)
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %d rows with unmapped / missing values.", dropped)

    logger.info("Clean dataset shape: %s", df.shape)
    return df


def build_features(df: pd.DataFrame):
    """Split DataFrame into feature matrix X and target vector y."""
    X = df[FEATURE_COLS].astype(float)
    y = df[TARGET_COL].astype(float)
    return X, y


def train(X: pd.DataFrame, y: pd.Series, n_neighbors: int = 3) -> KNeighborsRegressor:
    """Fit a KNeighborsRegressor and return the trained model."""
    model = KNeighborsRegressor(n_neighbors=n_neighbors)
    model.fit(X, y)
    logger.info("Model trained with %d neighbors.", n_neighbors)
    return model


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict:
    """Return a dict of evaluation metrics (train-set + 5-fold CV)."""
    y_pred = model.predict(X)

    metrics = {
        "r2":  round(r2_score(y, y_pred), 4),
        "mae": round(mean_absolute_error(y, y_pred), 4),
        "rmse": round(np.sqrt(mean_squared_error(y, y_pred)), 4),
    }

    cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
    metrics["cv_r2_mean"] = round(cv_scores.mean(), 4)
    metrics["cv_r2_std"]  = round(cv_scores.std(), 4)

    logger.info("Evaluation → %s", metrics)
    return metrics


def save_model(model, path: str) -> None:
    """Persist model to disk using pickle."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Model saved to %s", path)


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

def main():
    df    = load_data(DATA_PATH)
    df    = preprocess(df)
    X, y  = build_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model   = train(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)

    print("\n===== Model Evaluation (Test Set) =====")
    for k, v in metrics.items():
        print(f"  {k:<16}: {v}")
    print("=" * 40)

    save_model(model, MODEL_PATH)
    print(f"\nModel saved → {MODEL_PATH}")


if __name__ == "__main__":
    main()
