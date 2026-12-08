#!/usr/bin/env python3
"""Generate DMCV-RAG ablation-study figures from recorded experiment results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "figures"


def load_ablation_results() -> pd.DataFrame:
    path = RESULTS_DIR / "ablation_dmc_v2.csv"

    if not path.exists():
        raise FileNotFoundError(f"Ablation results not found: {path}")

    frame = pd.read_csv(path)

    if frame.empty:
        raise ValueError("The ablation results file is empty.")

    if len(frame.columns) < 2:
        raise ValueError(
            "Ablation results require a configuration column and at least "
            "one metric column."
        )

    return frame


def identify_configuration_column(frame: pd.DataFrame) -> str:
    candidates = (
        "configuration",
        "variant",
        "ablation",
        "method",
        "model",
        "system",
        "setting",
    )

    lookup = {column.strip().lower(): column for column in frame.columns}

    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]

    # Fall back only when there is exactly one non-numeric column.
    non_numeric = [
        column for column in frame.columns
        if not pd.api.types.is_numeric_dtype(
            pd.to_numeric(frame[column], errors="coerce")
        )
    ]

    if len(non_numeric) == 1:
        return non_numeric[0]

    raise ValueError(
        "Cannot identify the ablation configuration column. "
        f"Available columns: {list(frame.columns)}"
    )


def identify_metric_columns(
    frame: pd.DataFrame,
    configuration_column: str,
) -> list[str]:
    metrics = []

    for column in frame.columns:
        if column == configuration_column:
            continue

        converted = pd.to_numeric(frame[column], errors="coerce")

        if converted.notna().all():
            metrics.append(column)

    if not metrics:
        raise ValueError("No numeric ablation metrics were found.")

    return metrics


def generate_ablation_plot(
    frame: pd.DataFrame,
    configuration_column: str,
    metric_columns: list[str],
    output_dir: Path,
) -> Path:
    configurations = frame[configuration_column].astype(str)

    figure, axes = plt.subplots(
        1,
        len(metric_columns),
        figsize=(5.2 * len(metric_columns), 4.8),
        squeeze=False,
    )

    for axis, metric in zip(axes[0], metric_columns):
        values = pd.to_numeric(frame[metric], errors="raise")

        bars = axis.bar(
            configurations,
            values,
            edgecolor="black",
            linewidth=0.7,
        )

        axis.set_title(metric.replace("_", " ").title())
        axis.set_ylabel(metric)
        axis.set_xlabel("Ablation configuration")
        axis.tick_params(axis="x", rotation=30)
        axis.grid(axis="y", linestyle="--", alpha=0.3)

        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    figure.suptitle("DMCV-RAG Ablation Study")
    figure.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "ablation_comparison.png"

    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)

    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate DMCV-RAG ablation figures."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    args = parser.parse_args()

    frame = load_ablation_results()
    configuration_column = identify_configuration_column(frame)
    metric_columns = identify_metric_columns(frame, configuration_column)

    destination = generate_ablation_plot(
        frame=frame,
        configuration_column=configuration_column,
        metric_columns=metric_columns,
        output_dir=args.output_dir.resolve(),
    )

    print("Ablation figure generated:", destination)
    print("Configurations:", len(frame))
    print("Metrics:", ", ".join(metric_columns))


if __name__ == "__main__":
    main()
