"""Leakage-safe feature engineering and preprocessing for DeliveryIQ."""
from __future__ import annotations
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["distance_km", "item_count", "estimated_prep_mins", "estimated_total_mins"]
CATEGORICAL_FEATURES = ["is_rainy", "is_peak_hour"]
SAFE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "is_late"


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add only checkout-available deterministic features; never use actual outcomes."""
    out = df.copy()
    required = {"distance_km", "estimated_prep_mins"}
    missing = required.difference(out.columns)
    if missing:
        raise ValueError(f"Missing columns required for feature engineering: {sorted(missing)}")
    out["estimated_total_mins"] = out["estimated_prep_mins"] + 2.0 * out["distance_km"]
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """All learned preprocessing is fitted inside the estimator Pipeline."""
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("prep", preprocessor), ("model", classifier)])
