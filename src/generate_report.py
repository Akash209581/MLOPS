"""Generate comprehensive PDF report for Set 12 submission (Task 5)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import (
    ARTIFACTS_DIR,
    DATA_PROCESSED_DIR,
    FEATURE_STORE_DIR,
    MODELS_DIR,
    REPORTS_DIR,
)


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def _styled_table(data: List[List[Any]], col_widths=None) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b365d")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 1), (0, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f7fa")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def build_pdf_report(output_pdf: Path = REPORTS_DIR / "Set12_MLOps_Report.pdf") -> Path:
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    dataset_summary = _load_json(DATA_PROCESSED_DIR / "dataset_summary.json")
    feature_meta = _load_json(FEATURE_STORE_DIR / "feature_metadata.json")
    manifest = _load_json(MODELS_DIR / "model_manifest.json")
    api_demo = _load_json(ARTIFACTS_DIR / "api_demo.json")
    prefect_summary = _load_json(ARTIFACTS_DIR / "prefect_run_summary.json")

    ci_log_path = ARTIFACTS_DIR / "pytest_output.txt"
    if ci_log_path.exists():
        raw_bytes = ci_log_path.read_bytes()
        if raw_bytes.startswith(b"\xff\xfe") or raw_bytes.startswith(b"\xfe\xff"):
            ci_log = raw_bytes.decode("utf-16")
        else:
            ci_log = raw_bytes.decode("utf-8", errors="replace")
    else:
        ci_log = "See tests/"

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontSize=15,
        textColor=colors.HexColor("#1b365d"),
        spaceAfter=6,
    )
    h2 = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#1b365d"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.2, leading=13)
    mono = ParagraphStyle(
        "Mono",
        parent=styles["Code"],
        fontSize=7.8,
        leading=10,
        backColor=colors.HexColor("#f5f5f5"),
        borderPadding=5,
    )

    story: List[Any] = []

    # Title
    story.append(
        Paragraph(
            "Set 12: Predicting Early Filter Backwash Requirement at a Water Treatment Plant",
            h1,
        )
    )
    story.append(
        Paragraph(
            "End-to-End MLOps Solution Report: Architecture, Data Versioning, Feature Store, "
            "MLflow Tracking, Prefect Automation, CI/CD, and FastAPI Serving",
            body,
        )
    )
    story.append(Spacer(1, 0.14 * inch))

    # 1. Architecture
    story.append(Paragraph("1. System Architecture & Pipeline Overview", h2))
    story.append(
        Paragraph(
            "The solution implements a reproducible, zero-leakage MLOps architecture: "
            "(1) <b>src/generate_data.py</b> synthesizes V1 (800 normal records, seed 42) and "
            "V2 (400 monsoon-shifted records, seed 43) and performs stratified 60/20/20 splits "
            "(seed 21) into training, validation, and locked test partitions. "
            "(2) <b>src/features.py</b> &amp; <b>src/feature_store.py</b> define domain-driven "
            "transformations wrapped in a scikit-learn Pipeline fitted strictly on training data "
            "and materialized to <i>feature_store/filter_features.parquet</i>. "
            "(3) <b>src/train.py</b> executes feature-set comparisons, data-version experiments, "
            "and 5-fold CV hyperparameter tuning across 5+ distinct model families, tracking all "
            "runs in MLflow (<i>sqlite:///mlflow.db</i>) and registering the best model solely by "
            "validation macro F1-score. "
            "(4) <b>src/flow.py</b> orchestrates the workflow in Prefect. "
            "(5) <b>src/api.py</b> serves the frozen pipeline via FastAPI (<i>/health</i>, "
            "<i>/predict</i>), verified by <b>pytest</b> and GitHub Actions CI, alongside batch "
            "scoring via <b>predict.py</b>.",
            body,
        )
    )

    # 2. Datasets & Drift Summary
    story.append(Paragraph("2. Dataset Versioning & Split Summary", h2))
    ds_rows = [
        ["Dataset Version", "Total Rows", "Positive Rate", "Train (60%)", "Val (20%)", "Locked Test (20%)"],
        [
            "V1 (Normal, seed=42)",
            dataset_summary["V1"]["rows"],
            f"{dataset_summary['V1']['positive_rate']:.3f}",
            dataset_summary["V1"]["splits"]["train"],
            dataset_summary["V1"]["splits"]["val"],
            dataset_summary["V1"]["splits"]["test"],
        ],
        [
            "V2 (Monsoon, seed=43)",
            dataset_summary["V2"]["rows"],
            f"{dataset_summary['V2']['positive_rate']:.3f}",
            dataset_summary["V2"]["splits"]["train"],
            dataset_summary["V2"]["splits"]["val"],
            dataset_summary["V2"]["splits"]["test"],
        ],
        [
            "Pooled (V1 + V2)",
            dataset_summary["pooled"]["rows"],
            f"{dataset_summary['pooled']['positive_rate']:.3f}",
            dataset_summary["pooled"]["splits"]["train"],
            dataset_summary["pooled"]["splits"]["val"],
            dataset_summary["pooled"]["splits"]["test"],
        ],
    ]
    story.append(_styled_table(ds_rows))

    # 3. Feature Store & Feature Comparison
    story.append(Paragraph("3. Feature Engineering & Feature Store Reuse", h2))
    story.append(
        Paragraph(
            f"Materialized feature store contains <b>{feature_meta['row_counts']['total']}</b> rows "
            f"across 6 derived physical features (without target, noise, or simulation formula): "
            "<i>solids_loading_rate</i>, <i>hydraulic_resistance</i>, "
            "<i>coagulation_deficit_load</i>, <i>cumulative_filtered_volume</i>, "
            "<i>media_pressure_stress</i>, and <i>storm_turbidity_shock</i>. "
            f"Best selected feature set: <b>{manifest['best_feature_set']}</b>. "
            "Live inference uses the exact same <i>DomainFeatureTransformer</i> inside the frozen "
            "scikit-learn Pipeline, verified bit-for-bit against the Parquet feature store.",
            body,
        )
    )
    fc_rows = [["Feature Set", "# Features", "Algorithm", "Val Macro F1", "Val Accuracy"]]
    for item in manifest["feature_comparison"]:
        fc_rows.append(
            [
                item["feature_set"],
                item["num_features"],
                item["algorithm"],
                f"{item['val_macro_f1']:.4f}",
                f"{item['val_accuracy']:.4f}",
            ]
        )
    story.append(_styled_table(fc_rows))

    # 4. Model Comparison & MLflow Evidence
    story.append(Paragraph("4. Model Comparison & MLflow Registry Evidence", h2))
    story.append(
        Paragraph(
            f"MLflow Experiment: <b>{manifest['experiment_name']}</b> | "
            f"Registered Model: <b>{manifest['registered_model_name']} "
            f"v{manifest['registered_model_version']}</b> | "
            f"Winner (by Validation Macro F1): <b>{manifest['selected_model_name']}</b><br/>"
            f"Frozen Pipeline SHA-256: <font name='Courier' size='7.5'>{manifest['frozen_model_sha256']}</font>",
            body,
        )
    )

    lb_rows = [
        ["Model Name", "Run ID (short)", "Val Macro F1", "Val Prec.", "Val Recall", "Val Acc.", "Val V1 F1", "Val V2 F1"]
    ]
    for row in manifest["validation_leaderboard"]:
        vp = row["val_pooled"]
        lb_rows.append(
            [
                row["model_name"],
                row["mlflow_run_id"][:10],
                f"{vp['macro_f1']:.4f}",
                f"{vp['precision_macro']:.4f}",
                f"{vp['recall_macro']:.4f}",
                f"{vp['accuracy']:.4f}",
                f"{row['val_v1']['macro_f1']:.4f}",
                f"{row['val_v2']['macro_f1']:.4f}",
            ]
        )
    story.append(_styled_table(lb_rows))
    story.append(Spacer(1, 0.1 * inch))

    lb_img = ARTIFACTS_DIR / "validation_leaderboard.png"
    if lb_img.exists():
        story.append(Image(str(lb_img), width=5.6 * inch, height=2.9 * inch))

    # 5. Locked Test Set Evaluation
    story.append(Paragraph("5. Locked Test Set Evaluation (V1, V2, Pooled)", h2))
    test_rows = [
        ["Model", "Split", "Macro F1", "Precision", "Recall", "Accuracy", "Confusion Matrix [[TN,FP],[FN,TP]]"]
    ]
    for model_key, label in [("final_model", manifest["selected_model_name"]), ("baseline", "LogisticRegression_Baseline")]:
        for split_name in ("V1", "V2", "pooled"):
            m = manifest["locked_test_evaluation"][model_key][split_name]
            test_rows.append(
                [
                    label,
                    split_name,
                    f"{m['macro_f1']:.4f}",
                    f"{m['precision_macro']:.4f}",
                    f"{m['recall_macro']:.4f}",
                    f"{m['accuracy']:.4f}",
                    str(m["confusion_matrix"]),
                ]
            )
    story.append(_styled_table(test_rows))
    story.append(Spacer(1, 0.1 * inch))

    cm_final = ARTIFACTS_DIR / "cm_test_final_pooled.png"
    cm_base = ARTIFACTS_DIR / "cm_test_baseline_pooled.png"
    if cm_final.exists() and cm_base.exists():
        img_tbl = Table(
            [[Image(str(cm_base), width=2.8 * inch, height=2.3 * inch), Image(str(cm_final), width=2.8 * inch, height=2.3 * inch)]],
            colWidths=[3.0 * inch, 3.0 * inch],
        )
        story.append(img_tbl)

    # 6. Prefect & CI/CD Evidence
    story.append(Paragraph("6. Workflow Automation (Prefect) & CI/CD Evidence", h2))
    story.append(
        Paragraph(
            f"Prefect Flow: <b>{prefect_summary['flow_name']}</b> | Status: <b>{prefect_summary['status']}</b> | "
            f"Registered v{prefect_summary['registered_model_version']} | "
            f"Pooled Test Macro F1: <b>{prefect_summary['test_pooled_macro_f1']:.4f}</b>.<br/>"
            "GitHub Actions CI (<i>.github/workflows/ci.yml</i>) executes <b>pytest</b> "
            "(valid schema, feature parity, valid API requests, invalid API rejections for "
            "negative turbidity and chemical dose efficiency &gt; 100%, and <i>predict.py</i> CLI).",
            body,
        )
    )
    story.append(Paragraph(html.escape(ci_log).replace("\n", "<br/>"), mono))

    # 7. FastAPI Serving Evidence
    story.append(Paragraph("7. FastAPI Serving Demonstration (HTTP Client)", h2))
    api_lines = [
        f"GET /health -> {api_demo['health']['status_code']} {json.dumps(api_demo['health']['body'])}",
        f"POST /predict (Valid Low-Risk) -> {api_demo['valid_request_1']['status_code']} {json.dumps(api_demo['valid_request_1']['response'])}",
        f"POST /predict (Valid Monsoon High-Risk) -> {api_demo['valid_request_2']['status_code']} {json.dumps(api_demo['valid_request_2']['response'])}",
        f"POST /predict (Invalid inlet_turbidity=-5.0) -> {api_demo['invalid_request_negative_turbidity']['status_code']} (Rejected)",
        f"POST /predict (Invalid chemical_dose_efficiency=105.0) -> {api_demo['invalid_request_chem_efficiency_gt_100']['status_code']} (Rejected)",
    ]
    story.append(Paragraph("<br/>".join(html.escape(line) for line in api_lines), mono))

    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    doc.build(story)
    return output_pdf


if __name__ == "__main__":
    pdf_path = build_pdf_report()
    print(f"Generated PDF report at {pdf_path}")
