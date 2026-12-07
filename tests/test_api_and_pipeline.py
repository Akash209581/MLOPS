"""Automated tests for data schema, feature parity, FastAPI endpoints, and batch CLI (Task 4)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from predict import run_batch_prediction
from src.api import app, load_serving_artifacts
from src.config import BASE_FEATURES, DATA_RAW_DIR, FEATURE_RANGES, ID_COLUMN, MODELS_DIR
from src.features import FEATURE_SETS, build_preprocessing_pipeline


def test_raw_datasets_exist_and_match_schema():
    v1_path = DATA_RAW_DIR / "dataset_v1.csv"
    v2_path = DATA_RAW_DIR / "dataset_v2.csv"
    assert v1_path.exists(), "Missing V1 raw dataset"
    assert v2_path.exists(), "Missing V2 raw dataset"

    v1 = pd.read_csv(v1_path)
    v2 = pd.read_csv(v2_path)
    assert len(v1) == 800
    assert len(v2) == 400

    expected_cols = [ID_COLUMN] + BASE_FEATURES + ["early_backwash_required"]
    assert list(v1.columns) == expected_cols
    assert list(v2.columns) == expected_cols

    for df in (v1, v2):
        for col, (lo, hi) in FEATURE_RANGES.items():
            assert (df[col] >= lo).all() and (df[col] <= hi).all(), f"{col} out of range"
        assert set(df["heavy_rain_alert"].unique()).issubset({0, 1})
        assert set(df["early_backwash_required"].unique()).issubset({0, 1})


def test_training_inference_feature_parity():
    v1 = pd.read_csv(DATA_RAW_DIR / "dataset_v1.csv").head(20)
    pipe = build_preprocessing_pipeline("engineered_full")
    transformed_train = pipe.fit_transform(v1[BASE_FEATURES])
    transformed_infer = pipe.transform(v1[BASE_FEATURES])
    assert transformed_train.shape == (20, len(FEATURE_SETS["engineered_full"]))
    assert (transformed_train == transformed_infer).all()


def test_api_health_and_valid_predictions():
    load_serving_artifacts.cache_clear()
    assert (MODELS_DIR / "final_pipeline.joblib").exists(), "Frozen model pipeline missing"

    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"
    assert health_resp.json()["model_loaded"] is True

    # Valid case 1: Low-stress normal operation -> Continue Operation
    low_risk_payload = {
        "record_id": "TEST_LOW_01",
        "inlet_turbidity": 8.5,
        "differential_pressure": 0.25,
        "flow_rate": 45.0,
        "hours_since_backwash": 6,
        "filter_media_age": 4,
        "water_temperature": 20.0,
        "chemical_dose_efficiency": 94.0,
        "heavy_rain_alert": 0,
    }
    resp_low = client.post("/predict", json=low_risk_payload)
    assert resp_low.status_code == 200
    body_low = resp_low.json()
    assert body_low["prediction_label"] == "Continue Operation"
    assert body_low["prediction_code"] == 0

    # Valid case 2: Severe monsoon clogging condition -> Early Backwash Required
    high_risk_payload = {
        "record_id": "TEST_HIGH_02",
        "inlet_turbidity": 92.0,
        "differential_pressure": 1.85,
        "flow_rate": 140.0,
        "hours_since_backwash": 64,
        "filter_media_age": 32,
        "water_temperature": 33.0,
        "chemical_dose_efficiency": 46.0,
        "heavy_rain_alert": 1,
    }
    resp_high = client.post("/predict", json=high_risk_payload)
    assert resp_high.status_code == 200
    body_high = resp_high.json()
    assert body_high["prediction_label"] == "Early Backwash Required"
    assert body_high["prediction_code"] == 1


@pytest.mark.parametrize(
    "bad_field,bad_value",
    [
        ("inlet_turbidity", -5.0),
        ("chemical_dose_efficiency", 105.0),
    ],
)
def test_api_rejects_invalid_inputs(bad_field: str, bad_value: float):
    client = TestClient(app)
    payload = {
        "record_id": "TEST_INVALID",
        "inlet_turbidity": 25.0,
        "differential_pressure": 0.8,
        "flow_rate": 80.0,
        "hours_since_backwash": 24,
        "filter_media_age": 12,
        "water_temperature": 24.0,
        "chemical_dose_efficiency": 85.0,
        "heavy_rain_alert": 0,
    }
    payload[bad_field] = bad_value
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_batch_predict_cli(tmp_path: Path):
    sample_in = pd.read_csv(DATA_RAW_DIR / "dataset_v2.csv").head(15).drop(
        columns=["early_backwash_required"]
    )
    in_csv = tmp_path / "unseen_input.csv"
    out_csv = tmp_path / "predictions_out.csv"
    sample_in.to_csv(in_csv, index=False)

    out_df = run_batch_prediction(in_csv, out_csv)
    assert out_csv.exists()
    loaded = pd.read_csv(out_csv)
    assert list(loaded.columns) == ["record_id", "prediction"]
    assert len(loaded) == 15
    assert set(loaded["prediction"].unique()).issubset({0, 1})
    assert (loaded["record_id"] == out_df["record_id"]).all()
