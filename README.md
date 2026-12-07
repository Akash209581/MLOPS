# Set 12: Predicting Early Filter Backwash Requirement at a Water Treatment Plant

End-to-end MLOps pipeline for predicting whether a water treatment filtration unit requires early backwashing before its next scheduled maintenance interval.

## Project Structure

- `src/generate_data.py` — Synthetic dataset generator for V1 (800 normal records, seed 42) and V2 (400 monsoon-shifted records, seed 43), plus stratified 60/20/20 splits (seed 21).
- `data/raw/` — `dataset_v1.csv` and `dataset_v2.csv`.
- `data/processed/` — Versioned and pooled train/val/test CSV splits and `dataset_summary.json`.
- `src/features.py` & `src/feature_store.py` — Domain feature engineering (`DomainFeatureTransformer`) and reusable feature store (`feature_store/filter_features.parquet`, `feature_store/filter_features.csv`).
- `src/train.py` — Feature combination comparison, data-version comparison, 5-fold CV hyperparameter tuning across 5+ algorithms, MLflow experiment tracking & model registry (`early_backwash_classifier`), frozen pipeline serialization, and locked test evaluation.
- `src/flow.py` — Prefect end-to-end automation workflow (`set12-backwash-mlops-pipeline`).
- `src/api.py` — FastAPI model serving (`/health`, `/predict`) with strict input validation rejecting negative turbidity and chemical dose efficiency > 100%.
- `predict.py` — Batch scoring CLI accepting `--input` and `--output` CSV paths and writing `record_id` and `prediction` (0/1).
- `tests/test_api_and_pipeline.py` & `.github/workflows/ci.yml` — Automated pytest suite and GitHub Actions CI workflow.
- `reports/Set12_MLOps_Report.pdf` — Final technical report with architecture, experiments, model comparison, CI/workflow evidence, and API outputs.

## Quickstart

```bash
# Run full Prefect automated pipeline
python -m src.flow

# Run tests
pytest -v tests/test_api_and_pipeline.py

# Start FastAPI server
uvicorn src.api:app --host 0.0.0.0 --port 8000

# Run batch CLI inference
python predict.py --input data/processed/pooled_test.csv --output artifacts/batch_predictions.csv
```
