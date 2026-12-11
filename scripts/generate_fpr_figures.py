"""Generate report SVG figures from the prepared-data manifest and benchmark."""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "report_assets"
MANIFEST = ROOT / "data" / "ml-data_manifest.json"
METADATA = ASSETS / "FPR_benchmark_metadata.json"


def text(x: float, y: float, value: str, size: int = 14, anchor: str = "start", weight: str = "normal") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-size="{size}px" font-family="Arial, sans-serif" font-weight="{weight}">'
        f'{html.escape(value)}</text>'
    )


def write_dataset_split(manifest: dict) -> None:
    width, height = 980, 500
    left, right, top, bottom = 185, 70, 110, 85
    plot_width = width - left - right
    bars = [
        ("Training", manifest["train_class_counts"], manifest["train_rows"]),
        ("Test", manifest["test_class_counts"], manifest["test_rows"]),
    ]
    colors = {"BENIGN": "#4477aa", "MALICIOUS": "#dd8452"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        text(width / 2, 38, "Prepared dataset: class balance in the fixed split", 22, "middle", "bold"),
        text(width / 2, 65, "Counts from data/ml-data_manifest.json; balancing is part of preparation", 13, "middle"),
    ]
    for tick in range(0, 101, 20):
        x = left + plot_width * tick / 100
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height-bottom}" stroke="#dddddd"/>')
        parts.append(text(x, height - bottom + 25, f"{tick}%", 12, "middle"))
    for index, (label, counts, total) in enumerate(bars):
        y = top + 90 + index * 130
        parts.append(text(left - 18, y + 28, f"{label} (n={total:,})", 15, "end"))
        x = left
        for class_name in ("BENIGN", "MALICIOUS"):
            count = counts[class_name]
            segment = plot_width * count / total
            parts.append(f'<rect x="{x:.2f}" y="{y}" width="{segment:.2f}" height="58" fill="{colors[class_name]}"/>')
            parts.append(text(x + segment / 2, y + 26, class_name, 13, "middle", "bold"))
            parts.append(text(x + segment / 2, y + 45, f"{count:,} ({count/total:.0%})", 12, "middle"))
            x += segment
    parts.append(text(width / 2, height - 22, "Class share within each split", 13, "middle"))
    parts.append("</svg>")
    (ASSETS / "FPR_dataset_split.svg").write_text("\n".join(parts), encoding="utf-8")


def write_confusion_matrices(metadata: dict) -> None:
    width, height = 1160, 760
    models = ["Naive Bayes", "Decision Tree", "Logistic Regression", "Random Forest"]
    matrices = metadata["confusion_matrices"]
    positions = [(35, 80), (595, 80), (35, 410), (595, 410)]
    colors = {"correct": "#b7d9c5", "error": "#f0b7ad"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        text(width / 2, 36, "Confusion matrices on the 3,672-row test split", 22, "middle", "bold"),
        text(width / 2, 60, "Rows = actual class; columns = predicted class. Green = correct, red = error.", 13, "middle"),
    ]
    for model_name, (x0, y0) in zip(models, positions):
        matrix = matrices[model_name]
        parts.append(text(x0 + 235, y0 + 15, model_name, 18, "middle", "bold"))
        cell = 84
        grid_x, grid_y = x0 + 205, y0 + 95
        parts.append(text(grid_x + cell / 2, grid_y - 13, "Predicted BENIGN", 12, "middle"))
        parts.append(text(grid_x + cell * 1.5, grid_y - 13, "Predicted MALICIOUS", 12, "middle"))
        parts.append(text(x0 + 12, grid_y + cell / 2, "Actual BENIGN", 12))
        parts.append(text(x0 + 12, grid_y + cell * 1.5, "Actual MALICIOUS", 12))
        for r in range(2):
            for c in range(2):
                correct = r == c
                x, y = grid_x + c * cell, grid_y + r * cell
                parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{colors["correct" if correct else "error"]}" stroke="#555555"/>')
                parts.append(text(x + cell / 2, y + cell / 2 + 7, f"{matrix[r][c]:,}", 20, "middle", "bold"))
    parts.append("</svg>")
    (ASSETS / "FPR_confusion_matrices.svg").write_text("\n".join(parts), encoding="utf-8")


def write_architecture() -> None:
    width, height = 1180, 560
    boxes = [
        (35, 115, 205, 112, "User and CSV", ["Authenticated user", "Uploads feature CSV"]),
        (300, 115, 235, 112, "Existing ML pipeline", ["Validate / preprocess", "Predict with saved model"]),
        (595, 115, 220, 112, "Compact summary", ["Flow/class counts", "Model and timestamp"]),
        (875, 115, 260, 112, "Firestore", ["users/{verified_uid}", "History + aggregates"]),
        (875, 350, 260, 112, "Monitoring dashboard", ["History from Firestore", "Charts and refresh"]),
        (300, 350, 235, 112, "Firebase Authentication", ["Email/password", "ID token + refresh token"]),
        (595, 350, 220, 112, "Server verification", ["Admin verifies token", "UID is not caller supplied"]),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        text(width / 2, 38, "Machine-learning and Firebase integration", 23, "middle", "bold"),
        text(width / 2, 66, "Network features stay in the Python application; Firestore stores per-user scan summaries only", 14, "middle"),
    ]
    for x, y, w, h, title, lines in boxes:
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="#edf3f8" stroke="#4169a1" stroke-width="2"/>')
        parts.append(text(x + w / 2, y + 29, title, 16, "middle", "bold"))
        parts.append(text(x + w / 2, y + 58, lines[0], 12, "middle"))
        parts.append(text(x + w / 2, y + 81, lines[1], 12, "middle"))
    arrows = [
        (240, 171, 300, 171),
        (535, 171, 595, 171),
        (815, 171, 875, 171),
        (1005, 227, 1005, 350),
        (535, 406, 595, 406),
        (815, 406, 875, 406),
        (420, 350, 420, 227),
    ]
    for x1, y1, x2, y2 in arrows:
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#4169a1" stroke-width="3" marker-end="url(#arrow)"/>')
    parts.insert(1, '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#4169a1"/></marker></defs>')
    parts.append(text(590, 510, "Firestore Admin access bypasses Security Rules; application code verifies tokens and derives the UID path.", 13, "middle"))
    parts.append("</svg>")
    (ASSETS / "FPR_architecture.svg").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    write_dataset_split(manifest)
    write_confusion_matrices(metadata)
    write_architecture()
    print("Generated FPR_dataset_split.svg, FPR_confusion_matrices.svg, and FPR_architecture.svg")


if __name__ == "__main__":
    main()
