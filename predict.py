"""Batch CLI prediction script accepting --input and --output CSV paths (Task 5)."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.config import BASE_FEATURES, ID_COLUMN, MODELS_DIR


def run_batch_prediction(
    input_csv: Path,
    output_csv: Path,
    model_path: Path = MODELS_DIR / "final_pipeline.joblib",
) -> pd.DataFrame:
    """Load frozen pipeline and write record_id and prediction (0/1) columns."""
    df = pd.read_csv(input_csv)
    missing = [c for c in [ID_COLUMN] + BASE_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    pipeline = joblib.load(model_path)
    preds = pipeline.predict(df[BASE_FEATURES]).astype(int)

    out_df = pd.DataFrame(
        {
            ID_COLUMN: df[ID_COLUMN],
            "prediction": preds,
        }
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict early filter backwash requirement from an input CSV."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV file.")
    parser.add_argument("--output", required=True, help="Path to output CSV file.")
    parser.add_argument(
        "--model",
        default=str(MODELS_DIR / "final_pipeline.joblib"),
        help="Path to frozen fitted pipeline joblib.",
    )
    args = parser.parse_args()

    out_df = run_batch_prediction(
        input_csv=Path(args.input),
        output_csv=Path(args.output),
        model_path=Path(args.model),
    )
    print(f"Wrote {len(out_df)} predictions to {args.output}")


if __name__ == "__main__":
    main()
