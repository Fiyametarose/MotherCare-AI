"""Reproduce the synthetic-only held-out evaluation and save a report and chart."""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

from data_generator import generate_maternal_dataset
from model import train_model

METRICS = ("precision", "recall", "f1-score")
COLORS = ("#3157a4", "#2a8f78", "#d18b32")


def render_class_metrics_svg(
    metrics: dict, model_name: str, test_rows: int
) -> str:
    classes = [
        name
        for name, result in metrics.items()
        if (
            isinstance(result, dict)
            and all(key in result for key in METRICS)
            and not name.endswith("avg")
        )
    ]
    if not classes:
        raise ValueError("Classification report contains no per-class metrics.")

    width, height = 840, 420
    chart_top, chart_bottom = 112, 324
    chart_height = chart_bottom - chart_top
    group_width = 210
    chart_left = 105
    bar_width = 30
    bar_gap = 8
    group_gap = (group_width - (len(METRICS) * bar_width + 2 * bar_gap)) / 2
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" '
        f'aria-labelledby="title description" viewBox="0 0 {width} {height}">',
        "<title id=\"title\">Held-out synthetic classification metrics</title>",
        (
            '<desc id="description">Per-class precision, recall, and F1 score '
            f'for {test_rows} generated test rows using {html.escape(model_name)}. '
            "The target labels are synthetic rule-derived tiers, not clinical outcomes.</desc>"
        ),
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="40" y="42" font-size="24" font-weight="700" fill="#17233b">'
        "Held-out synthetic evaluation</text>",
        (
            f'<text x="40" y="70" font-size="14" fill="#526078">'
            f'{html.escape(model_name)} · {test_rows} generated test rows · '
            "metrics do not measure clinical validity</text>"
        ),
    ]

    for tick in range(5):
        value = tick / 4
        y = chart_bottom - value * chart_height
        parts.append(
            f'<line x1="{chart_left}" y1="{y:.1f}" x2="790" y2="{y:.1f}" '
            'stroke="#e1e6ef" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="78" y="{y + 5:.1f}" text-anchor="end" '
            f'font-size="12" fill="#526078">{value:.2f}</text>'
        )

    for class_index, class_name in enumerate(classes):
        group_x = chart_left + 24 + class_index * group_width
        for metric_index, (metric, color) in enumerate(zip(METRICS, COLORS)):
            value = float(metrics[class_name][metric])
            bar_x = group_x + group_gap + metric_index * (bar_width + bar_gap)
            bar_height = value * chart_height
            bar_y = chart_bottom - bar_height
            parts.append(
                f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_width}" '
                f'height="{bar_height:.1f}" rx="3" fill="{color}">'
                f'<title>{html.escape(class_name)} {metric}: {value:.3f}</title>'
                "</rect>"
            )
        support = int(metrics[class_name]["support"])
        parts.append(
            f'<text x="{group_x + group_width / 2:.1f}" y="350" '
            'text-anchor="middle" font-size="14" fill="#17233b">'
            f'{html.escape(class_name)}</text>'
        )
        parts.append(
            f'<text x="{group_x + group_width / 2:.1f}" y="371" '
            'text-anchor="middle" font-size="12" fill="#526078">'
            f'test support: {support}</text>'
        )

    legend_x = 230
    for index, (metric, color) in enumerate(zip(METRICS, COLORS)):
        x = legend_x + index * 150
        parts.append(
            f'<rect x="{x}" y="390" width="12" height="12" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{x + 18}" y="401" font-size="12" fill="#33415c">'
            f'{html.escape(metric.title())}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def run_evaluation(
    output_dir: Path, n_samples: int = 1500, seed: int = 42
) -> dict:
    if n_samples < 1:
        raise ValueError("n_samples must be positive.")

    dataset = generate_maternal_dataset(n_samples=n_samples, seed=seed)
    classifier, encoder, metrics = train_model(dataset, save=False)
    model_name = type(classifier).__name__
    test_rows = math.ceil(n_samples * 0.2)
    report = {
        "experiment": "synthetic held-out classification",
        "dataset": {
            "generator": "generate_maternal_dataset",
            "rows": n_samples,
            "seed": seed,
            "classes": [str(label) for label in encoder.classes_],
            "labels": "illustrative rule-derived tiers from generated features",
            "class_counts": {
                str(label): int(count)
                for label, count in dataset["RiskLevel"].value_counts().items()
            },
        },
        "split": {
            "train_rows": n_samples - test_rows,
            "test_rows": test_rows,
            "test_fraction": 0.2,
            "random_state": 42,
            "stratified_by": "RiskLevel",
        },
        "model": model_name,
        "metrics": metrics,
        "limitations": [
            "The held-out rows are synthetic and come from the same generator as training.",
            "Targets are derived from illustrative rules using generated input features.",
            "These results measure recovery of those synthetic rules, not clinical outcomes or safety.",
            "The evaluation is not evidence of real-world or external validity.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "synthetic_evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "synthetic_evaluation.svg").write_text(
        render_class_metrics_svg(metrics, model_name, test_rows),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()
    report = run_evaluation(args.output_dir, args.samples, args.seed)
    print(
        json.dumps(
            {
                "model": report["model"],
                "accuracy": report["metrics"]["accuracy"],
                "macro_avg": report["metrics"]["macro avg"],
                "artifacts": [
                    str(args.output_dir / "synthetic_evaluation.json"),
                    str(args.output_dir / "synthetic_evaluation.svg"),
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
