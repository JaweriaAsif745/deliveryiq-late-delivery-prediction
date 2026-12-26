"""Validated single-row and batch inference for the saved DeliveryIQ pipeline."""
from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pipeline import SAFE_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"


class OrderInput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    distance_km: float = Field(gt=0, le=50)
    item_count: int = Field(ge=1, le=50)
    estimated_prep_mins: float = Field(ge=1, le=120)
    is_rainy: int = Field(ge=0, le=1)
    is_peak_hour: int = Field(ge=0, le=1)


def _dump_validated(valid: OrderInput) -> dict:
    return valid.model_dump()


def score_order(raw_order: dict, threshold: float = 0.35, model=None) -> dict:
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1")
    # Validation occurs before any call to predict_proba.
    valid = OrderInput.model_validate(raw_order)
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    row = add_domain_features(pd.DataFrame([_dump_validated(valid)]))[SAFE_FEATURES]
    probability = float(pipe.predict_proba(row)[0, 1])
    return {"prob_late": probability, "warn_late": probability >= threshold,
            "decision_cutoff": threshold}


def score_dataframe(df: pd.DataFrame, threshold: float = 0.35, model=None) -> pd.DataFrame:
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    results = []
    for index, row in df.iterrows():
        raw = row.to_dict()
        try:
            scored = score_order(raw, threshold=threshold, model=pipe)
            results.append({**raw, **scored, "status": "OK"})
        except (ValidationError, TypeError, ValueError) as exc:
            results.append({**raw, "prob_late": None, "warn_late": None,
                            "decision_cutoff": threshold, "status": f"REJECTED: {exc}"})
    return pd.DataFrame(results, index=df.index)


def score_csv(csv_path: Path, threshold: float = 0.35) -> pd.DataFrame:
    return score_dataframe(pd.read_csv(csv_path), threshold=threshold)


if __name__ == "__main__":
    sample = {"distance_km": 6.8, "item_count": 3, "estimated_prep_mins": 11,
              "is_rainy": 1, "is_peak_hour": 1}
    print(score_order(sample))
