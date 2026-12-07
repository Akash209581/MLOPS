"""Domain feature engineering and automated preprocessing pipeline (Task 1 & Task 2)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import BASE_FEATURES

DERIVED_SOLIDS = [
    "solids_loading_rate",
    "coagulation_deficit_load",
]

DERIVED_MINIMAL = [
    "solids_loading_rate",
    "hydraulic_resistance",
    "coagulation_deficit_load",
]

DERIVED_EXTENDED = [
    "cumulative_filtered_volume",
    "media_pressure_stress",
    "storm_turbidity_shock",
]

FEATURE_SETS: Dict[str, List[str]] = {
    "base_only": list(BASE_FEATURES),
    "engineered_solids": list(BASE_FEATURES) + DERIVED_SOLIDS,
    "engineered_minimal": list(BASE_FEATURES) + DERIVED_MINIMAL,
    "engineered_full": list(BASE_FEATURES) + DERIVED_MINIMAL + DERIVED_EXTENDED,
}


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute interpretable domain-specific features without target or equation leakage.

    Derived features:
    - solids_loading_rate: inlet_turbidity * flow_rate (mass flux of suspended solids)
    - hydraulic_resistance: differential_pressure / flow_rate (Darcy resistance delta-P / Q)
    - coagulation_deficit_load: inlet_turbidity * (100 - chemical_dose_efficiency) / 100
    - cumulative_filtered_volume: hours_since_backwash * flow_rate (volume filtered since wash)
    - media_pressure_stress: filter_media_age * differential_pressure (aged bed pressure load)
    - storm_turbidity_shock: heavy_rain_alert * inlet_turbidity (monsoon shock loading)
    """
    out = df[BASE_FEATURES].copy()

    out["solids_loading_rate"] = out["inlet_turbidity"] * out["flow_rate"]
    out["hydraulic_resistance"] = out["differential_pressure"] / np.maximum(
        out["flow_rate"], 1e-6
    )
    out["coagulation_deficit_load"] = (
        out["inlet_turbidity"] * (100.0 - out["chemical_dose_efficiency"]) / 100.0
    )
    out["cumulative_filtered_volume"] = out["hours_since_backwash"] * out["flow_rate"]
    out["media_pressure_stress"] = out["filter_media_age"] * out["differential_pressure"]
    out["storm_turbidity_shock"] = out["heavy_rain_alert"] * out["inlet_turbidity"]
    return out


class DomainFeatureTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer ensuring identical training and inference transformations."""

    def __init__(self, feature_set: str = "engineered_full") -> None:
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(
                f"Unknown feature_set '{self.feature_set}'. Choose from {list(FEATURE_SETS)}"
            )
        self.feature_names_out_ = list(FEATURE_SETS[self.feature_set])
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=BASE_FEATURES)
        engineered = compute_derived_features(X)
        selected = engineered[self.feature_names_out_]
        return selected.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.feature_names_out_, dtype=object)


def build_preprocessing_pipeline(feature_set: str = "engineered_full") -> Pipeline:
    """Create an unfitted preprocessing pipeline (fitted strictly on training records)."""
    return Pipeline(
        steps=[
            ("feature_engineering", DomainFeatureTransformer(feature_set=feature_set)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
