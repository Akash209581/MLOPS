"""Prefect workflow automating data generation, feature store, training & evaluation (Task 4)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

from src.config import ARTIFACTS_DIR, ROOT_DIR

os.environ.setdefault("PREFECT_HOME", str(ROOT_DIR / ".prefect"))
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / ".mplconfig"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from prefect import flow, get_run_logger, task

from src.feature_store import build_feature_store
from src.generate_data import generate_and_save_all
from src.train import run_training_and_evaluation


@task(name="generate-and-split-datasets", retries=1)
def task_generate_data() -> Dict[str, Any]:
    logger = get_run_logger()
    summary = generate_and_save_all()
    logger.info(
        "Generated V1 (%s rows) and V2 (%s rows).",
        summary["V1"]["rows"],
        summary["V2"]["rows"],
    )
    return summary


@task(name="build-feature-store", retries=1)
def task_build_feature_store(_data_summary: Dict[str, Any]) -> Dict[str, Any]:
    logger = get_run_logger()
    meta = build_feature_store()
    logger.info("Materialized feature store with %s total records.", meta["row_counts"]["total"])
    return meta


@task(name="train-tune-track-and-evaluate")
def task_train_and_evaluate(_feature_meta: Dict[str, Any]) -> Dict[str, Any]:
    logger = get_run_logger()
    manifest = run_training_and_evaluation()
    logger.info(
        "Registered %s v%s (%s). Pooled test macro F1=%.4f",
        manifest["registered_model_name"],
        manifest["registered_model_version"],
        manifest["selected_model_name"],
        manifest["locked_test_evaluation"]["final_model"]["pooled"]["macro_f1"],
    )
    return manifest


@flow(name="set12-backwash-mlops-pipeline")
def backwash_mlops_flow() -> Dict[str, Any]:
    """End-to-end automated Prefect pipeline for Set 12."""
    data_summary = task_generate_data()
    feature_meta = task_build_feature_store(data_summary)
    manifest = task_train_and_evaluate(feature_meta)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    prefect_summary = {
        "flow_name": "set12-backwash-mlops-pipeline",
        "status": "COMPLETED",
        "selected_model": manifest["selected_model_name"],
        "registered_model_version": manifest["registered_model_version"],
        "val_macro_f1": manifest["validation_leaderboard"][0]["val_pooled"]["macro_f1"],
        "test_pooled_macro_f1": manifest["locked_test_evaluation"]["final_model"]["pooled"][
            "macro_f1"
        ],
    }
    with open(ARTIFACTS_DIR / "prefect_run_summary.json", "w", encoding="utf-8") as fp:
        json.dump(prefect_summary, fp, indent=2)
    return manifest


if __name__ == "__main__":
    out = backwash_mlops_flow()
    print(f"Prefect flow completed. Final model: {out['selected_model_name']}")
