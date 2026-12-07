"""Synthetic dataset generation and versioned splitting for Set 12."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    BASE_FEATURES,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FEATURE_RANGES,
    ID_COLUMN,
    SPLIT_SEED,
    TARGET_COLUMN,
    V1_N,
    V1_SEED,
    V2_N,
    V2_SEED,
)


def _map_to_physical(u: np.ndarray, low: float, high: float) -> np.ndarray:
    return low + u * (high - low)


def _recompute_normalized(x: np.ndarray, low: float, high: float) -> np.ndarray:
    return (x - low) / (high - low)


def generate_dataset(version: str, n_records: int, seed: int) -> pd.DataFrame:
    """Generate synthetic water treatment filtration records for V1 or V2.

    V1: normal operation; all continuous normalized draws ~ U(0, 1).
    V2: changed monsoon condition; a, b, c ~ U(0.25, 1.0), g ~ U(0.0, 0.75).
    """
    rng = np.random.default_rng(seed)

    if version == "V1":
        u_a = rng.uniform(0.0, 1.0, size=n_records)
        u_b = rng.uniform(0.0, 1.0, size=n_records)
        u_c = rng.uniform(0.0, 1.0, size=n_records)
        u_d = rng.uniform(0.0, 1.0, size=n_records)
        u_e = rng.uniform(0.0, 1.0, size=n_records)
        u_f = rng.uniform(0.0, 1.0, size=n_records)
        u_g = rng.uniform(0.0, 1.0, size=n_records)
    elif version == "V2":
        u_a = rng.uniform(0.25, 1.0, size=n_records)
        u_b = rng.uniform(0.25, 1.0, size=n_records)
        u_c = rng.uniform(0.25, 1.0, size=n_records)
        u_d = rng.uniform(0.0, 1.0, size=n_records)
        u_e = rng.uniform(0.0, 1.0, size=n_records)
        u_f = rng.uniform(0.0, 1.0, size=n_records)
        u_g = rng.uniform(0.0, 0.75, size=n_records)
    else:
        raise ValueError(f"Unsupported dataset version: {version}")

    # Binary input uses Bernoulli(0.5)
    heavy_rain_alert = rng.binomial(1, 0.5, size=n_records).astype(int)

    # Map normalized draws to physical ranges
    inlet_turbidity = np.round(_map_to_physical(u_a, *FEATURE_RANGES["inlet_turbidity"]), 4)
    differential_pressure = np.round(
        _map_to_physical(u_b, *FEATURE_RANGES["differential_pressure"]), 4
    )
    flow_rate = np.round(_map_to_physical(u_c, *FEATURE_RANGES["flow_rate"]), 4)

    # Round integer counts to valid integer bounds
    hours_since_backwash = np.rint(
        _map_to_physical(u_d, *FEATURE_RANGES["hours_since_backwash"])
    ).astype(int)
    filter_media_age = np.rint(
        _map_to_physical(u_e, *FEATURE_RANGES["filter_media_age"])
    ).astype(int)

    water_temperature = np.round(_map_to_physical(u_f, *FEATURE_RANGES["water_temperature"]), 4)
    chemical_dose_efficiency = np.round(
        _map_to_physical(u_g, *FEATURE_RANGES["chemical_dose_efficiency"]), 4
    )

    # Recompute normalized values from physical inputs
    a = _recompute_normalized(inlet_turbidity, *FEATURE_RANGES["inlet_turbidity"])
    b = _recompute_normalized(differential_pressure, *FEATURE_RANGES["differential_pressure"])
    c = _recompute_normalized(flow_rate, *FEATURE_RANGES["flow_rate"])
    d = _recompute_normalized(hours_since_backwash, *FEATURE_RANGES["hours_since_backwash"])
    e = _recompute_normalized(filter_media_age, *FEATURE_RANGES["filter_media_age"])
    f = _recompute_normalized(water_temperature, *FEATURE_RANGES["water_temperature"])
    g = _recompute_normalized(chemical_dose_efficiency, *FEATURE_RANGES["chemical_dose_efficiency"])
    h = heavy_rain_alert.astype(float)

    # Latent risk score and independent Gaussian noise N(0, 0.09^2)
    risk_score = (
        0.17 * a
        + 0.17 * b
        + 0.10 * c
        + 0.15 * d
        + 0.09 * e
        + 0.05 * f
        + 0.10 * (1.0 - g)
        + 0.06 * h
        + 0.16 * a * c
    )
    noise = rng.normal(loc=0.0, scale=0.09, size=n_records)
    early_backwash_required = ((risk_score + noise) >= 0.54).astype(int)

    record_ids = [f"{version}_{i:04d}" for i in range(1, n_records + 1)]

    df = pd.DataFrame(
        {
            ID_COLUMN: record_ids,
            "inlet_turbidity": inlet_turbidity,
            "differential_pressure": differential_pressure,
            "flow_rate": flow_rate,
            "hours_since_backwash": hours_since_backwash,
            "filter_media_age": filter_media_age,
            "water_temperature": water_temperature,
            "chemical_dose_efficiency": chemical_dose_efficiency,
            "heavy_rain_alert": heavy_rain_alert,
            TARGET_COLUMN: early_backwash_required,
        }
    )
    return df


def split_dataset(
    df: pd.DataFrame, seed: int = SPLIT_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60% train / 20% validation / 20% locked test split."""
    train_df, temp_df = train_test_split(
        df,
        test_size=0.40,
        random_state=seed,
        stratify=df[TARGET_COLUMN],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df[TARGET_COLUMN],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def generate_and_save_all(
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
) -> Dict[str, dict]:
    """Generate V1 and V2 raw datasets and persist 60/20/20 splits."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    v1_df = generate_dataset("V1", V1_N, V1_SEED)
    v2_df = generate_dataset("V2", V2_N, V2_SEED)

    v1_path = raw_dir / "dataset_v1.csv"
    v2_path = raw_dir / "dataset_v2.csv"
    v1_df.to_csv(v1_path, index=False)
    v2_df.to_csv(v2_path, index=False)

    v1_train, v1_val, v1_test = split_dataset(v1_df, SPLIT_SEED)
    v2_train, v2_val, v2_test = split_dataset(v2_df, SPLIT_SEED)

    for prefix, splits in [
        ("v1", (v1_train, v1_val, v1_test)),
        ("v2", (v2_train, v2_val, v2_test)),
    ]:
        for name, part in zip(["train", "val", "test"], splits):
            part.to_csv(processed_dir / f"{prefix}_{name}.csv", index=False)

    pooled_train = pd.concat([v1_train, v2_train], ignore_index=True)
    pooled_val = pd.concat([v1_val, v2_val], ignore_index=True)
    pooled_test = pd.concat([v1_test, v2_test], ignore_index=True)

    pooled_train.to_csv(processed_dir / "pooled_train.csv", index=False)
    pooled_val.to_csv(processed_dir / "pooled_val.csv", index=False)
    pooled_test.to_csv(processed_dir / "pooled_test.csv", index=False)

    summary = {
        "V1": {
            "rows": len(v1_df),
            "positive_rate": float(v1_df[TARGET_COLUMN].mean()),
            "splits": {"train": len(v1_train), "val": len(v1_val), "test": len(v1_test)},
            "feature_means": v1_df[BASE_FEATURES].mean().round(4).to_dict(),
        },
        "V2": {
            "rows": len(v2_df),
            "positive_rate": float(v2_df[TARGET_COLUMN].mean()),
            "splits": {"train": len(v2_train), "val": len(v2_val), "test": len(v2_test)},
            "feature_means": v2_df[BASE_FEATURES].mean().round(4).to_dict(),
        },
        "pooled": {
            "rows": len(v1_df) + len(v2_df),
            "positive_rate": float(
                pd.concat([v1_df, v2_df], ignore_index=True)[TARGET_COLUMN].mean()
            ),
            "splits": {
                "train": len(pooled_train),
                "val": len(pooled_val),
                "test": len(pooled_test),
            },
        },
    }

    with open(processed_dir / "dataset_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    return summary


if __name__ == "__main__":
    info = generate_and_save_all()
    print(json.dumps(info, indent=2))
