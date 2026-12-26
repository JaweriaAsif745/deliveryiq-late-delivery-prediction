from pathlib import Path
import sys
import pandas as pd
import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import predict
from pipeline import SAFE_FEATURES, add_domain_features, build_pipeline


def test_domain_feature_is_checkout_safe():
    row = pd.DataFrame([{"distance_km": 5, "estimated_prep_mins": 10}])
    result = add_domain_features(row)
    assert result.loc[0, "estimated_total_mins"] == 20
    assert "delivery_mins" not in SAFE_FEATURES


def test_invalid_order_rejected_before_prediction():
    with pytest.raises(ValidationError):
        predict.score_order({"distance_km": -1, "item_count": 2,
            "estimated_prep_mins": 10, "is_rainy": 0, "is_peak_hour": 0})


def test_pipeline_has_column_transformer_and_probability():
    from sklearn.linear_model import LogisticRegression
    from sklearn.compose import ColumnTransformer
    x = pd.DataFrame([
        {"distance_km": 1., "item_count": 1, "estimated_prep_mins": 8, "is_rainy": 0, "is_peak_hour": 0},
        {"distance_km": 8., "item_count": 5, "estimated_prep_mins": 14, "is_rainy": 1, "is_peak_hour": 1},
        {"distance_km": 2., "item_count": 2, "estimated_prep_mins": 9, "is_rainy": 0, "is_peak_hour": 0},
        {"distance_km": 7., "item_count": 4, "estimated_prep_mins": 13, "is_rainy": 1, "is_peak_hour": 1},
    ])
    x = add_domain_features(x)[SAFE_FEATURES]
    y = [0, 1, 0, 1]
    pipe = build_pipeline(LogisticRegression()).fit(x, y)
    assert isinstance(pipe.named_steps["prep"], ColumnTransformer)
    assert pipe.predict_proba(x).shape == (4, 2)
