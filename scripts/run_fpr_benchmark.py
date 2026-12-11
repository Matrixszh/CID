"""Run a reproducible, single-run benchmark on the prepared fixed split.

This script does not overwrite model artifacts or evaluation reports. It saves
report-specific metrics, metadata, and SVG charts under report_assets/ so the
figures and evidence can be included in the project repository.
"""
from __future__ import annotations

import csv
import html
import json
import os
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import DATA_DIR, MODELS

LABELS = ["BENIGN", "MALICIOUS"]
ASSET_DIR = Path(__file__).resolve().parents[1] / "report_assets"
OUTPUT_CSV = ASSET_DIR / "FPR_benchmark.csv"
OUTPUT_METADATA = ASSET_DIR / "FPR_benchmark_metadata.json"


def svg_score_chart(rows: list[dict[str, object]], output: Path) -> None:
    width, height = 1120, 610
    left, right, top, bottom = 260, 50, 70, 90
    plot_width = width - left - right
    plot_height = height - top - bottom
    colors = ["#4169a1", "#68a357", "#d99b36", "#9a6fb0"]
    metrics = [
        ("accuracy", "Accuracy"),
        ("malicious_precision", "Malicious precision"),
        ("malicious_recall", "Malicious recall"),
        ("malicious_f1", "Malicious F1"),
    ]
    row_height = plot_height / max(len(rows), 1)
    bar_height = min(15, row_height / 5)
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="560" y="32" text-anchor="middle" font-size="22" font-family="Arial" font-weight="bold">Fixed-split benchmark metrics</text>',
        '<text x="560" y="55" text-anchor="middle" font-size="13" font-family="Arial">Single run per model; balanced holdout, 3,672 rows</text>',
    ]
    for tick in range(0, 11, 2):
        x = left + plot_width * tick / 10
        pieces.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height-bottom}" stroke="#dddddd"/>')
        pieces.append(f'<text x="{x:.1f}" y="{height-bottom+24}" text-anchor="middle" font-size="12" font-family="Arial">{tick*10}%</text>')
    for row_index, row in enumerate(rows):
        center_y = top + row_height * (row_index + 0.5)
        pieces.append(f'<text x="{left-14}" y="{center_y+5:.1f}" text-anchor="end" font-size="15" font-family="Arial">{html.escape(str(row["algorithm"]))}</text>')
        start_y = center_y - (len(metrics) * (bar_height + 4)) / 2
        for metric_index, (key, label) in enumerate(metrics):
            value = float(row[key])
            y = start_y + metric_index * (bar_height + 4)
            bar_width = plot_width * value
            pieces.append(f'<rect x="{left}" y="{y:.1f}" width="{bar_width:.2f}" height="{bar_height}" rx="2" fill="{colors[metric_index]}"/>')
            label_x = min(left + bar_width + 7, width - 45)
            pieces.append(f'<text x="{label_x:.1f}" y="{y+bar_height-2:.1f}" font-size="11" font-family="Arial">{value:.3f}</text>')
    legend_x = left
    for index, (_, label) in enumerate(metrics):
        x = legend_x + index * 205
        pieces.append(f'<rect x="{x}" y="{height-35}" width="13" height="13" fill="{colors[index]}"/>')
        pieces.append(f'<text x="{x+19}" y="{height-24}" font-size="12" font-family="Arial">{label}</text>')
    pieces.append('</svg>')
    output.write_text("\n".join(pieces), encoding="utf-8")


def svg_runtime_chart(rows: list[dict[str, object]], output: Path) -> None:
    width, height = 1000, 500
    left, right, top, bottom = 225, 70, 75, 75
    plot_width = width - left - right
    plot_height = height - top - bottom
    max_time = max(float(row["fit_seconds"]) for row in rows) or 1.0
    row_height = plot_height / max(len(rows), 1)
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="500" y="32" text-anchor="middle" font-size="22" font-family="Arial" font-weight="bold">Single-run local runtime comparison</text>',
        '<text x="500" y="55" text-anchor="middle" font-size="13" font-family="Arial">Fit and prediction durations; timings vary by hardware and system load</text>',
    ]
    for tick in range(0, 6):
        value = max_time * tick / 5
        x = left + plot_width * tick / 5
        pieces.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height-bottom}" stroke="#dddddd"/>')
        pieces.append(f'<text x="{x:.1f}" y="{height-bottom+24}" text-anchor="middle" font-size="12" font-family="Arial">{value:.2f}s</text>')
    for index, row in enumerate(rows):
        y = top + row_height * (index + 0.5)
        pieces.append(f'<text x="{left-14}" y="{y+5:.1f}" text-anchor="end" font-size="14" font-family="Arial">{html.escape(str(row["algorithm"]))}</text>')
        fit = float(row["fit_seconds"])
        predict = float(row["predict_seconds"])
        pieces.append(f'<rect x="{left}" y="{y-13:.1f}" width="{plot_width*fit/max_time:.2f}" height="12" fill="#4169a1"/>')
        pieces.append(f'<rect x="{left}" y="{y+3:.1f}" width="{plot_width*predict/max_time:.2f}" height="12" fill="#d99b36"/>')
        pieces.append(f'<text x="{min(left+plot_width*fit/max_time+5, width-60):.1f}" y="{y-3:.1f}" font-size="11" font-family="Arial">fit {fit:.3f}s</text>')
        pieces.append(f'<text x="{min(left+plot_width*predict/max_time+5, width-65):.1f}" y="{y+13:.1f}" font-size="11" font-family="Arial">predict {predict:.3f}s</text>')
    pieces.extend([
        f'<rect x="{left}" y="{height-29}" width="13" height="13" fill="#4169a1"/>',
        f'<text x="{left+19}" y="{height-18}" font-size="12" font-family="Arial">Fit</text>',
        f'<rect x="{left+80}" y="{height-29}" width="13" height="13" fill="#d99b36"/>',
        f'<text x="{left+99}" y="{height-18}" font-size="12" font-family="Arial">Predict</text>',
        '</svg>',
    ])
    output.write_text("\n".join(pieces), encoding="utf-8")


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    train_path = DATA_DIR / "train_mosaic.csv.zip"
    test_path = DATA_DIR / "test_mosaic.csv.zip"
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    target_columns = {column.lower(): column for column in train.columns}
    target_column = target_columns.get("label")
    test_target_column = {column.lower(): column for column in test.columns}.get("label")
    if target_column is None or test_target_column is None:
        raise ValueError("Prepared train/test files must contain a label target column.")
    if target_column != test_target_column:
        raise ValueError("Training and test target columns do not match.")
    X_train, y_train = train.drop(columns=[target_column]), train[target_column]
    X_test, y_test = test.drop(columns=[target_column]), test[target_column]
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and test feature columns do not match in order.")
    if sorted(y_train.unique()) != LABELS or sorted(y_test.unique()) != LABELS:
        raise ValueError("Expected BENIGN and MALICIOUS labels in both partitions.")

    records: list[dict[str, object]] = []
    confusion: dict[str, list[list[int]]] = {}
    reports: dict[str, str] = {}
    fit_warnings_by_model: dict[str, list[str]] = {}
    for algorithm, (configured_model, _) in MODELS.items():
        model = clone(configured_model)
        fit_start = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured_warnings:
            warnings.simplefilter("always")
            model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - fit_start
        fit_warnings = [
            f"{warning.category.__name__}: {warning.message}"
            for warning in captured_warnings
        ]
        fit_warnings_by_model[algorithm] = fit_warnings
        for warning_message in fit_warnings:
            print(f"WARNING {algorithm}: {warning_message}")
        predict_start = time.perf_counter()
        predictions = model.predict(X_test)
        predict_seconds = time.perf_counter() - predict_start
        matrix = confusion_matrix(y_test, predictions, labels=LABELS)
        confusion[algorithm] = matrix.tolist()
        reports[algorithm] = classification_report(y_test, predictions, digits=6, zero_division=0)
        records.append({
            "algorithm": algorithm,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "feature_count": int(X_train.shape[1]),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "malicious_precision": float(precision_score(y_test, predictions, pos_label="MALICIOUS", zero_division=0)),
            "malicious_recall": float(recall_score(y_test, predictions, pos_label="MALICIOUS", zero_division=0)),
            "malicious_f1": float(f1_score(y_test, predictions, pos_label="MALICIOUS", zero_division=0)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
            "fit_seconds": float(fit_seconds),
            "predict_seconds": float(predict_seconds),
            "prediction_rows_per_second": float(len(X_test) / predict_seconds) if predict_seconds else None,
            "fit_warnings": " | ".join(fit_warnings),
        })
        print(f"{algorithm}: acc={records[-1]['accuracy']:.6f}, "
              f"malicious_f1={records[-1]['malicious_f1']:.6f}, "
              f"fit={fit_seconds:.4f}s, predict={predict_seconds:.4f}s")

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Prepared archive-derived fixed split (train_mosaic.csv.zip/test_mosaic.csv.zip)",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "features": X_train.shape[1],
        "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().to_dict().items()},
        "split_note": "Existing stratified random row-level split; no group or temporal holdout.",
        "transform": "None",
        "hyperparameter_tuning": False,
        "repetitions": 1,
        "timing_note": "Single local run; timings are hardware/load dependent, not a robust latency benchmark.",
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "confusion_matrix_labels": LABELS,
        "confusion_matrices": confusion,
        "classification_reports": reports,
        "fit_warnings": fit_warnings_by_model,
    }
    OUTPUT_METADATA.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    svg_score_chart(records, ASSET_DIR / "FPR_benchmark_scores.svg")
    svg_runtime_chart(records, ASSET_DIR / "FPR_benchmark_runtime.svg")
    print(f"Saved metrics: {OUTPUT_CSV}")
    print(f"Saved metadata/reports: {OUTPUT_METADATA}")
    print(f"Python {metadata['python']}; scikit-learn {metadata['scikit_learn']}; "
          f"logical CPUs {metadata['logical_cpu_count']}")


if __name__ == "__main__":
    main()
