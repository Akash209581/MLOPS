"""Reusable offline Feature Store materialization and retrieval (Task 2)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import pandas as pd

from src.config import (
    BASE_FEATURES,
    DATA_PROCESSED_DIR,
    FEATURE_STORE_DIR,
    ID_COLUMN,
    TARGET_COLUMN,
)
from src.features import DERIVED_EXTENDED, DERIVED_MINIMAL, FEATURE_SETS, compute_derived_features


def build_feature_store(
    processed_dir: Path = DATA_PROCESSED_DIR,
    feature_store_dir: Path = FEATURE_STORE_DIR,
) -> Dict[str, object]:
    """Compute and persist reusable features for V1 and V2 across all splits."""
    feature_store_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for version in ("v1", "v2"):
        for split in ("train", "val", "test"):
            df = pd.read_csv(processed_dir / f"{version}_{split}.csv")
            engineered = compute_derived_features(df)
            engineered.insert(0, ID_COLUMN, df[ID_COLUMN])
            engineered["dataset_version"] = version.upper()
            engineered["split"] = split
            engineered[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
            frames.append(engineered)

    store_df = pd.concat(frames, ignore_index=True)

    parquet_path = feature_store_dir / "filter_features.parquet"
    csv_path = feature_store_dir / "filter_features.csv"
    store_df.to_parquet(parquet_path, index=False)
    store_df.to_csv(csv_path, index=False)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "entity_key": ID_COLUMN,
        "target_column": TARGET_COLUMN,
        "base_features": BASE_FEATURES,
        "derived_features": {
            "solids_loading_rate": "inlet_turbidity * flow_rate",
            "hydraulic_resistance": "differential_pressure / max(flow_rate, 1e-6)",
            "coagulation_deficit_load": "inlet_turbidity * (100 - chemical_dose_efficiency) / 100",
            "cumulative_filtered_volume": "hours_since_backwash * flow_rate",
            "media_pressure_stress": "filter_media_age * differential_pressure",
            "storm_turbidity_shock": "heavy_rain_alert * inlet_turbidity",
        },
        "feature_sets": FEATURE_SETS,
        "row_counts": {
            "total": int(len(store_df)),
            "by_version": store_df["dataset_version"].value_counts().to_dict(),
            "by_split": store_df["split"].value_counts().to_dict(),
        },
        "files": {
            "parquet": str(parquet_path.name),
            "csv": str(csv_path.name),
        },
    }

    with open(feature_store_dir / "feature_metadata.json", "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)

    return metadata


def load_from_feature_store(
    split: str,
    version: str = "POOLED",
    feature_store_dir: Path = FEATURE_STORE_DIR,
) -> pd.DataFrame:
    """Retrieve versioned split records from the persisted feature store."""
    parquet_path = feature_store_dir / "filter_features.parquet"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    else:
        df = pd.read_csv(feature_store_dir / "filter_features.csv")

    subset = df[df["split"] == split].copy()
    if version.upper() in {"V1", "V2"}:
        subset = subset[subset["dataset_version"] == version.upper()].copy()
    elif version.upper() != "POOLED":
        raise ValueError(f"Unsupported version '{version}'. Expected V1, V2, or POOLED.")

    return subset.reset_index(drop=True)


if __name__ == "__main__":
    meta = build_feature_store()
    print(json.dumps(meta, indent=2))
