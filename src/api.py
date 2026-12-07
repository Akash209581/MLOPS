"""FastAPI serving application for Set 12 Early Filter Backwash Prediction (Task 4)."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import BASE_FEATURES, MODELS_DIR

DEFAULT_MODEL_PATH = MODELS_DIR / "final_pipeline.joblib"
DEFAULT_MANIFEST_PATH = MODELS_DIR / "model_manifest.json"


class FilterTelemetryInput(BaseModel):
    """Validated input schema enforcing physical sensor constraints."""

    record_id: Optional[str] = Field(default="api_request", description="Optional record ID")
    inlet_turbidity: float = Field(
        ...,
        ge=0.0,
        le=1000.0,
        description="Inlet turbidity in NTU (must be non-negative; normal range 1-100)",
    )
    differential_pressure: float = Field(
        ...,
        ge=0.0,
        le=20.0,
        description="Differential pressure in bar (must be non-negative; normal range 0.1-2.0)",
    )
    flow_rate: float = Field(
        ...,
        gt=0.0,
        le=1000.0,
        description="Flow rate in m3/h (must be positive; normal range 20-150)",
    )
    hours_since_backwash: int = Field(
        ...,
        ge=0,
        le=500,
        description="Hours elapsed since last backwash (normal range 1-72)",
    )
    filter_media_age: int = Field(
        ...,
        ge=0,
        le=240,
        description="Filter media age in months (normal range 1-36)",
    )
    water_temperature: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Water temperature in degrees C (normal range 15-38)",
    )
    chemical_dose_efficiency: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Chemical dosing efficiency in % (must be 0-100%)",
    )
    heavy_rain_alert: int = Field(
        ...,
        ge=0,
        le=1,
        description="Binary heavy rain alert indicator (0 or 1)",
    )


class PredictionResponse(BaseModel):
    record_id: str
    prediction_code: int
    prediction_label: str
    backwash_probability: float
    model_name: str
    model_version: str


@lru_cache(maxsize=1)
def load_serving_artifacts():
    model_path = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    manifest_path = Path(os.getenv("MANIFEST_PATH", str(DEFAULT_MANIFEST_PATH)))
    if not model_path.exists():
        raise FileNotFoundError(f"Frozen model not found at {model_path}")
    pipeline = joblib.load(model_path)
    manifest = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as fp:
            manifest = json.load(fp)
    return pipeline, manifest


app = FastAPI(
    title="Set 12: Water Treatment Early Filter Backwash API",
    description="Predicts whether a filtration unit requires early backwashing.",
    version="1.0.0",
)


@app.get("/health")
def health():
    """Health check endpoint reporting service and registered model readiness."""
    try:
        _, manifest = load_serving_artifacts()
        return {
            "status": "healthy",
            "model_loaded": True,
            "registered_model_name": manifest.get("registered_model_name", "early_backwash_classifier"),
            "registered_model_version": manifest.get("registered_model_version", "1"),
            "selected_model_name": manifest.get("selected_model_name", "unknown"),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: FilterTelemetryInput):
    """Predict early backwash requirement for a single filter telemetry payload."""
    pipeline, manifest = load_serving_artifacts()
    row = pd.DataFrame([{col: getattr(payload, col) for col in BASE_FEATURES}])
    pred_code = int(pipeline.predict(row)[0])

    if hasattr(pipeline, "predict_proba"):
        prob = float(pipeline.predict_proba(row)[0, 1])
    else:
        prob = float(pred_code)

    label = "Early Backwash Required" if pred_code == 1 else "Continue Operation"
    return PredictionResponse(
        record_id=payload.record_id or "api_request",
        prediction_code=pred_code,
        prediction_label=label,
        backwash_probability=round(prob, 6),
        model_name=str(manifest.get("selected_model_name", "frozen_pipeline")),
        model_version=str(manifest.get("registered_model_version", "1")),
    )
