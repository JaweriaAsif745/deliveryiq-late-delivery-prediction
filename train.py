"""Train, compare, evaluate once on the sealed test set, and save DeliveryIQ."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from pipeline import SAFE_FEATURES, TARGET_COL, add_domain_features, build_pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
REPORT_PATH = ROOT / "artifacts" / "training_report.json"
THRESHOLD = 0.35


def metrics_at_cutoff(y_true, probabilities, cutoff=THRESHOLD):
    preds = (probabilities >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def train_and_save() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\nCopy delivery_orders.csv from the supplied starter project's data/ folder."
        )
    orders = add_domain_features(pd.read_csv(DATA_PATH))
    if TARGET_COL not in orders:
        raise ValueError(f"Dataset must contain target column {TARGET_COL!r}.")
    X, y = orders[SAFE_FEATURES], orders[TARGET_COL].astype(int)

    # Split raw rows before fitting any imputer, encoder, scaler, or model.
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool
    )

    candidates = [
        ("DummyClassifier", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
        ("DecisionTree_depth3", DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=42)),
        ("RandomForest_200", RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=3,
                                                      class_weight="balanced", random_state=42)),
    ]
    scoreboard, fitted = [], {}
    for name, estimator in candidates:
        pipe = build_pipeline(estimator).fit(X_train, y_train)
        probs = pipe.predict_proba(X_val)[:, 1]
        score = metrics_at_cutoff(y_val, probs)
        scoreboard.append({"model": name, **score})
        fitted[name] = pipe

    # Select a real model using validation F1 only; the test set remains sealed.
    real_rows = [r for r in scoreboard if r["model"] != "DummyClassifier"]
    winner = max(real_rows, key=lambda r: (r["f1"], r["recall"], r["precision"]))
    best_name = winner["model"]

    # Refit the selected pipeline on train + validation, then evaluate test once.
    X_trainval = pd.concat([X_train, X_val], axis=0)
    y_trainval = pd.concat([y_train, y_val], axis=0)
    final_pipe = build_pipeline(dict(candidates)[best_name]).fit(X_trainval, y_trainval)
    test_probs = final_pipe.predict_proba(X_test)[:, 1]
    test_metrics = metrics_at_cutoff(y_test, test_probs)

    # Validation mistakes for transparent, concrete error analysis.
    val_pipe = fitted[best_name]
    val_probs = val_pipe.predict_proba(X_val)[:, 1]
    val_pred = (val_probs >= THRESHOLD).astype(int)
    error_frame = pd.DataFrame({"row_index": X_val.index, "actual": y_val.values,
                                "predicted": val_pred, "prob_late": val_probs})
    errors = error_frame[error_frame.actual != error_frame.predicted]
    fp_examples = errors[errors.actual.eq(0)].head(2).to_dict(orient="records")
    fn_examples = errors[errors.actual.eq(1)].head(2).to_dict(orient="records")

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, ARTIFACT_PATH)
    report = {
        "dataset_rows": int(len(orders)), "target": TARGET_COL,
        "safe_features": SAFE_FEATURES,
        "rejected_columns": {"order_id": "identifier, not a predictive feature",
            "actual_prep_mins": "known only after checkout; future information",
            "delivery_mins": "observed after delivery; direct target leakage"},
        "split": {"train": int(len(X_train)), "validation": int(len(X_val)),
                  "test": int(len(X_test)), "random_state": 42,
                  "strategy": "stratified 60/20/20"},
        "threshold": THRESHOLD, "winner": best_name,
        "validation_comparison": scoreboard, "test_metrics": test_metrics,
        "validation_false_positive_examples": fp_examples,
        "validation_false_negative_examples": fn_examples,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    score_df = pd.DataFrame(scoreboard)
    print("\n=== Validation comparison (same split, cutoff 0.35) ===")
    print(score_df.to_string(index=False))
    print(f"\nSelected: {best_name}\nSealed-test metrics: {json.dumps(test_metrics, indent=2)}")
    print(f"Saved pipeline: {ARTIFACT_PATH}\nSaved report: {REPORT_PATH}")
    return score_df


if __name__ == "__main__":
    train_and_save()
