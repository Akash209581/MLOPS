"""Model development, feature comparison, tuning, MLflow tracking & evaluation (Task 2 & 3)."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.config import (
    ARTIFACTS_DIR,
    BASE_FEATURES,
    FEATURE_STORE_DIR,
    MODELS_DIR,
    ROOT_DIR,
    SPLIT_SEED,
    TARGET_COLUMN,
)

os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / ".mplconfig"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.feature_store import load_from_feature_store
from src.features import FEATURE_SETS, build_preprocessing_pipeline

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


EXPERIMENT_NAME = "Set12_Early_Filter_Backwash"
REGISTERED_MODEL_NAME = "early_backwash_classifier"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute classification metrics with macro F1-score as primary metric."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_pos": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_pos": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": cm.tolist(),
        "support": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
    }


def _save_confusion_matrix_plot(cm: List[List[int]], title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Continue (0)", "Backwash (1)"])
    ax.set_yticklabels(["Continue (0)", "Backwash (1)"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, fontsize=10)
    thresh = arr.max() / 2.0 if arr.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_leaderboard_plot(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [r["model_name"] for r in records]
    f1s = [r["val_pooled"]["macro_f1"] for r in records]
    accs = [r["val_pooled"]["accuracy"] for r in records]

    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bars1 = ax.bar(x - width / 2, f1s, width, label="Val Macro F1", color="#1f77b4")
    bars2 = ax.bar(x + width / 2, accs, width, label="Val Accuracy", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Validation Performance Comparison (Pooled V1+V2)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.008,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _verify_feature_store_parity(train_df: pd.DataFrame) -> None:
    """Verify live preprocessing transformer matches materialized feature store columns."""
    transformer = build_preprocessing_pipeline("engineered_full").named_steps[
        "feature_engineering"
    ]
    transformer.fit(train_df[BASE_FEATURES])
    live_arr = transformer.transform(train_df[BASE_FEATURES])
    stored_cols = FEATURE_SETS["engineered_full"]
    stored_arr = train_df[stored_cols].to_numpy(dtype=float)
    if not np.allclose(live_arr, stored_arr, atol=1e-9):
        raise RuntimeError("Feature store parity check failed between stored and live features.")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_training_and_evaluation(
    feature_store_dir: Path = FEATURE_STORE_DIR,
    models_dir: Path = MODELS_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """Execute feature comparison, model training, tuning, MLflow tracking, and locked test eval."""
    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Configure local SQLite MLflow tracking & model registry
    tracking_db = (ROOT_DIR / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Load all splits from the reusable Feature Store (Task 2 reuse)
    train_pooled = load_from_feature_store("train", "POOLED", feature_store_dir)
    val_pooled = load_from_feature_store("val", "POOLED", feature_store_dir)
    val_v1 = load_from_feature_store("val", "V1", feature_store_dir)
    val_v2 = load_from_feature_store("val", "V2", feature_store_dir)

    train_v1 = load_from_feature_store("train", "V1", feature_store_dir)
    train_v2 = load_from_feature_store("train", "V2", feature_store_dir)

    test_v1 = load_from_feature_store("test", "V1", feature_store_dir)
    test_v2 = load_from_feature_store("test", "V2", feature_store_dir)
    test_pooled = load_from_feature_store("test", "POOLED", feature_store_dir)

    # Verify identical training/inference transformations against stored features
    _verify_feature_store_parity(train_pooled)

    X_train = train_pooled[BASE_FEATURES]
    y_train = train_pooled[TARGET_COLUMN].to_numpy()
    X_val = val_pooled[BASE_FEATURES]
    y_val = val_pooled[TARGET_COLUMN].to_numpy()
    X_val_v1 = val_v1[BASE_FEATURES]
    y_val_v1 = val_v1[TARGET_COLUMN].to_numpy()
    X_val_v2 = val_v2[BASE_FEATURES]
    y_val_v2 = val_v2[TARGET_COLUMN].to_numpy()

    # ------------------------------------------------------------------
    # Phase A (Task 2): Compare alternative feature combinations
    # ------------------------------------------------------------------
    feature_comparison: List[Dict[str, Any]] = []
    for fs_name in ("base_only", "engineered_solids", "engineered_minimal", "engineered_full"):
        for model_label, estimator in [
            ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=SPLIT_SEED)),
            ("GradientBoosting", GradientBoostingClassifier(random_state=SPLIT_SEED)),
        ]:
            pipe = Pipeline(
                steps=[
                    ("prep", build_preprocessing_pipeline(fs_name)),
                    ("clf", estimator),
                ]
            )
            pipe.fit(X_train, y_train)
            val_m = compute_metrics(y_val, pipe.predict(X_val))
            with mlflow.start_run(run_name=f"FeatureExp_{fs_name}_{model_label}"):
                mlflow.set_tag("stage", "feature_comparison")
                mlflow.log_param("data_version", "V1+V2_pooled")
                mlflow.log_param("feature_set", fs_name)
                mlflow.log_param("num_features", len(FEATURE_SETS[fs_name]))
                mlflow.log_param("algorithm", model_label)
                mlflow.log_metrics(
                    {
                        "val_macro_f1": val_m["macro_f1"],
                        "val_accuracy": val_m["accuracy"],
                        "val_precision_macro": val_m["precision_macro"],
                        "val_recall_macro": val_m["recall_macro"],
                    }
                )
            feature_comparison.append(
                {
                    "feature_set": fs_name,
                    "num_features": len(FEATURE_SETS[fs_name]),
                    "algorithm": model_label,
                    "val_macro_f1": val_m["macro_f1"],
                    "val_accuracy": val_m["accuracy"],
                }
            )

    # Choose best feature set for downstream modeling based on average validation macro F1
    fs_scores: Dict[str, float] = {}
    for fs_name in FEATURE_SETS:
        vals = [r["val_macro_f1"] for r in feature_comparison if r["feature_set"] == fs_name]
        fs_scores[fs_name] = float(np.mean(vals))
    best_feature_set = max(fs_scores, key=fs_scores.get)

    # ------------------------------------------------------------------
    # Phase B: Track data version experiments (V1-only vs V2-only vs Pooled)
    # ------------------------------------------------------------------
    data_version_comparison: List[Dict[str, Any]] = []
    for dv_name, dv_df in [
        ("V1_only", train_v1),
        ("V2_only", train_v2),
        ("V1+V2_pooled", train_pooled),
    ]:
        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessing_pipeline(best_feature_set)),
                ("clf", LogisticRegression(max_iter=1000, random_state=SPLIT_SEED)),
            ]
        )
        pipe.fit(dv_df[BASE_FEATURES], dv_df[TARGET_COLUMN].to_numpy())
        m_v1 = compute_metrics(y_val_v1, pipe.predict(X_val_v1))
        m_v2 = compute_metrics(y_val_v2, pipe.predict(X_val_v2))
        m_pool = compute_metrics(y_val, pipe.predict(X_val))
        with mlflow.start_run(run_name=f"DataVersion_{dv_name}"):
            mlflow.set_tag("stage", "data_version_comparison")
            mlflow.log_param("data_version", dv_name)
            mlflow.log_param("train_rows", len(dv_df))
            mlflow.log_param("feature_set", best_feature_set)
            mlflow.log_metrics(
                {
                    "val_v1_macro_f1": m_v1["macro_f1"],
                    "val_v2_macro_f1": m_v2["macro_f1"],
                    "val_pooled_macro_f1": m_pool["macro_f1"],
                }
            )
        data_version_comparison.append(
            {
                "train_data_version": dv_name,
                "train_rows": int(len(dv_df)),
                "val_v1_macro_f1": m_v1["macro_f1"],
                "val_v2_macro_f1": m_v2["macro_f1"],
                "val_pooled_macro_f1": m_pool["macro_f1"],
            }
        )

    # ------------------------------------------------------------------
    # Phase C (Task 3): Train & tune multiple distinct algorithms
    # ------------------------------------------------------------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    candidates: List[Tuple[str, Pipeline, Dict[str, Any] | None]] = [
        (
            "LogisticRegression_Baseline",
            Pipeline(
                steps=[
                    ("prep", build_preprocessing_pipeline("base_only")),
                    ("clf", LogisticRegression(max_iter=1000, random_state=SPLIT_SEED)),
                ]
            ),
            None,
        ),
        (
            "LogisticRegression_Tuned",
            Pipeline(
                steps=[
                    ("prep", build_preprocessing_pipeline(best_feature_set)),
                    ("clf", LogisticRegression(max_iter=2000, random_state=SPLIT_SEED)),
                ]
            ),
            {
                "prep__feature_engineering__feature_set": [
                    "base_only",
                    "engineered_solids",
                    "engineered_minimal",
                    "engineered_full",
                ],
                "clf__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0],
                "clf__class_weight": [None],
            },
        ),
        (
            "SVC_Tuned",
            Pipeline(
                steps=[
                    ("prep", build_preprocessing_pipeline(best_feature_set)),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=SVC(random_state=SPLIT_SEED),
                            cv=3,
                            ensemble=False,
                        ),
                    ),
                ]
            ),
            {
                "prep__feature_engineering__feature_set": ["engineered_solids", "engineered_full"],
                "clf__estimator__C": [0.1, 0.5, 1.0, 5.0, 10.0],
                "clf__estimator__kernel": ["linear", "rbf"],
            },
        ),
        (
            "RandomForest_Tuned",
            Pipeline(
                steps=[
                    ("prep", build_preprocessing_pipeline(best_feature_set)),
                    ("clf", RandomForestClassifier(random_state=SPLIT_SEED, n_jobs=-1)),
                ]
            ),
            {
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [4, 6, 8, None],
                "clf__min_samples_leaf": [2, 5, 10],
            },
        ),
        (
            "GradientBoosting_Tuned",
            Pipeline(
                steps=[
                    ("prep", build_preprocessing_pipeline(best_feature_set)),
                    ("clf", GradientBoostingClassifier(random_state=SPLIT_SEED)),
                ]
            ),
            {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__max_depth": [2, 3],
                "clf__subsample": [0.8, 1.0],
            },
        ),
        (
            "MLP_Tuned",
            Pipeline(
                steps=[
                    ("prep", build_preprocessing_pipeline(best_feature_set)),
                    (
                        "clf",
                        MLPClassifier(
                            max_iter=600,
                            early_stopping=True,
                            random_state=SPLIT_SEED,
                        ),
                    ),
                ]
            ),
            {
                "clf__hidden_layer_sizes": [(32,), (64, 32), (32, 16)],
                "clf__alpha": [0.001, 0.01, 0.1],
            },
        ),
    ]

    if HAS_XGB:
        candidates.append(
            (
                "XGBoost_Tuned",
                Pipeline(
                    steps=[
                        ("prep", build_preprocessing_pipeline(best_feature_set)),
                        (
                            "clf",
                            XGBClassifier(
                                random_state=SPLIT_SEED,
                                eval_metric="logloss",
                                n_jobs=-1,
                            ),
                        ),
                    ]
                ),
                {
                    "clf__n_estimators": [100, 200],
                    "clf__learning_rate": [0.03, 0.08],
                    "clf__max_depth": [2, 3, 4],
                    "clf__subsample": [0.8, 1.0],
                },
            )
        )

    leaderboard: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Pipeline] = {}
    run_ids: Dict[str, str] = {}

    for model_name, base_pipe, param_grid in candidates:
        if param_grid:
            search = GridSearchCV(
                estimator=base_pipe,
                param_grid=param_grid,
                scoring="f1_macro",
                cv=cv,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            best_params = search.best_params_
            cv_f1 = float(search.best_score_)
        else:
            best_pipe = base_pipe.fit(X_train, y_train)
            best_params = {"default_baseline": True}
            cv_f1 = float("nan")

        fitted_models[model_name] = best_pipe

        val_pooled_m = compute_metrics(y_val, best_pipe.predict(X_val))
        val_v1_m = compute_metrics(y_val_v1, best_pipe.predict(X_val_v1))
        val_v2_m = compute_metrics(y_val_v2, best_pipe.predict(X_val_v2))

        cm_path = artifacts_dir / f"cm_val_{model_name}.png"
        _save_confusion_matrix_plot(
            val_pooled_m["confusion_matrix"],
            f"Validation CM - {model_name}",
            cm_path,
        )

        with mlflow.start_run(run_name=model_name) as run:
            mlflow.set_tag("stage", "model_comparison")
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("data_version", "V1+V2_pooled")
            mlflow.log_param(
                "feature_set",
                "base_only" if model_name == "LogisticRegression_Baseline" else best_feature_set,
            )
            mlflow.log_param("train_rows", len(train_pooled))
            mlflow.log_param("val_rows", len(val_pooled))
            for pk, pv in best_params.items():
                mlflow.log_param(pk, str(pv))

            mlflow.log_metrics(
                {
                    "val_macro_f1": val_pooled_m["macro_f1"],
                    "val_precision_macro": val_pooled_m["precision_macro"],
                    "val_recall_macro": val_pooled_m["recall_macro"],
                    "val_accuracy": val_pooled_m["accuracy"],
                    "val_v1_macro_f1": val_v1_m["macro_f1"],
                    "val_v2_macro_f1": val_v2_m["macro_f1"],
                }
            )
            if not np.isnan(cv_f1):
                mlflow.log_metric("train_cv_macro_f1", cv_f1)

            mlflow.log_artifact(str(cm_path), artifact_path="confusion_matrices")
            signature = infer_signature(
                X_train.head(5).astype(float), best_pipe.predict(X_train.head(5))
            )
            mlflow.sklearn.log_model(
                sk_model=best_pipe,
                name="model",
                signature=signature,
                input_example=X_train.head(3).astype(float),
                serialization_format="cloudpickle",
            )
            run_ids[model_name] = run.info.run_id

        leaderboard.append(
            {
                "model_name": model_name,
                "mlflow_run_id": run_ids[model_name],
                "best_params": {k: str(v) for k, v in best_params.items()},
                "train_cv_macro_f1": None if np.isnan(cv_f1) else round(cv_f1, 6),
                "val_pooled": val_pooled_m,
                "val_v1": val_v1_m,
                "val_v2": val_v2_m,
            }
        )

    # Sort leaderboard strictly by validation pooled macro F1-score (Task 3)
    leaderboard.sort(key=lambda r: r["val_pooled"]["macro_f1"], reverse=True)
    winner_entry = leaderboard[0]
    winner_name = winner_entry["model_name"]
    winner_pipe = fitted_models[winner_name]
    baseline_pipe = fitted_models["LogisticRegression_Baseline"]

    _save_leaderboard_plot(leaderboard, artifacts_dir / "validation_leaderboard.png")

    # Register winning model in MLflow Model Registry
    winner_model_uri = f"runs:/{winner_entry['mlflow_run_id']}/model"
    reg_info = mlflow.register_model(model_uri=winner_model_uri, name=REGISTERED_MODEL_NAME)

    # Freeze fitted pipelines to disk
    final_pipeline_path = models_dir / "final_pipeline.joblib"
    baseline_pipeline_path = models_dir / "baseline_pipeline.joblib"
    joblib.dump(winner_pipe, final_pipeline_path)
    joblib.dump(baseline_pipe, baseline_pipeline_path)

    # ------------------------------------------------------------------
    # Phase D (Task 3): Evaluate final model and baseline on LOCKED test set
    # ------------------------------------------------------------------
    test_eval = {}
    for label, pipe in [
        ("baseline", baseline_pipe),
        ("final_model", winner_pipe),
    ]:
        test_eval[label] = {
            "V1": compute_metrics(
                test_v1[TARGET_COLUMN].to_numpy(), pipe.predict(test_v1[BASE_FEATURES])
            ),
            "V2": compute_metrics(
                test_v2[TARGET_COLUMN].to_numpy(), pipe.predict(test_v2[BASE_FEATURES])
            ),
            "pooled": compute_metrics(
                test_pooled[TARGET_COLUMN].to_numpy(), pipe.predict(test_pooled[BASE_FEATURES])
            ),
        }

    _save_confusion_matrix_plot(
        test_eval["final_model"]["pooled"]["confusion_matrix"],
        f"Locked Test CM (Pooled) - {winner_name}",
        artifacts_dir / "cm_test_final_pooled.png",
    )
    _save_confusion_matrix_plot(
        test_eval["baseline"]["pooled"]["confusion_matrix"],
        "Locked Test CM (Pooled) - LogisticRegression_Baseline",
        artifacts_dir / "cm_test_baseline_pooled.png",
    )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_name": EXPERIMENT_NAME,
        "mlflow_tracking_uri": f"sqlite:///{tracking_db}",
        "registered_model_name": REGISTERED_MODEL_NAME,
        "registered_model_version": str(reg_info.version),
        "selected_model_name": winner_name,
        "selected_mlflow_run_id": winner_entry["mlflow_run_id"],
        "best_feature_set": best_feature_set,
        "feature_columns_input": BASE_FEATURES,
        "frozen_model_path": str(final_pipeline_path.relative_to(ROOT_DIR)),
        "frozen_model_sha256": _sha256_file(final_pipeline_path),
        "frozen_baseline_path": str(baseline_pipeline_path.relative_to(ROOT_DIR)),
        "feature_comparison": feature_comparison,
        "data_version_comparison": data_version_comparison,
        "validation_leaderboard": leaderboard,
        "locked_test_evaluation": test_eval,
    }

    with open(models_dir / "model_manifest.json", "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)

    with open(artifacts_dir / "mlflow_evidence.json", "w", encoding="utf-8") as fp:
        json.dump(
            {
                "experiment_name": EXPERIMENT_NAME,
                "registered_model_name": REGISTERED_MODEL_NAME,
                "registered_model_version": str(reg_info.version),
                "runs": [
                    {
                        "model_name": r["model_name"],
                        "run_id": r["mlflow_run_id"],
                        "val_macro_f1": r["val_pooled"]["macro_f1"],
                        "val_accuracy": r["val_pooled"]["accuracy"],
                    }
                    for r in leaderboard
                ],
            },
            fp,
            indent=2,
        )

    return manifest


if __name__ == "__main__":
    result = run_training_and_evaluation()
    print(f"Selected model: {result['selected_model_name']} (v{result['registered_model_version']})")
    print("Validation Leaderboard (Macro F1):")
    for row in result["validation_leaderboard"]:
        print(
            f"  {row['model_name']:30s} | Val F1={row['val_pooled']['macro_f1']:.4f} "
            f"| Acc={row['val_pooled']['accuracy']:.4f}"
        )
    print("Locked Test Macro F1 (Final vs Baseline):")
    for split_name in ("V1", "V2", "pooled"):
        f_m = result["locked_test_evaluation"]["final_model"][split_name]["macro_f1"]
        b_m = result["locked_test_evaluation"]["baseline"][split_name]["macro_f1"]
        print(f"  {split_name:8s}: Final={f_m:.4f} | Baseline={b_m:.4f}")
