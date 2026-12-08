#!/usr/bin/env python3
"""Generate DMCV-RAG benchmark performance and latency figures."""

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


def load_results(filename: str) -> pd.DataFrame:
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing experiment results: {path}")

    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"No observations found in {path.name}")

    return frame


def find_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    lookup = {column.strip().lower(): column for column in frame.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Could not identify a column matching {candidates}. "
        f"Available columns: {list(frame.columns)}"
    )


def numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any():
        raise ValueError(f"Column '{column}' contains missing or non-numeric values.")
    return values


def save_figure(fig: plt.Figure, output_dir: Path, filename: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / filename
    fig.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {destination}")


def plot_main_comparison(output_dir: Path) -> None:
    frame = load_results("main_comparison.csv")

    method_col = find_column(
        frame, ("method", "model", "system", "approach", "baseline")
    )

    excluded = {method_col}
    metric_columns = [
        column for column in frame.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(
            pd.to_numeric(frame[column], errors="coerce")
        )
        and pd.to_numeric(frame[column], errors="coerce").notna().all()
    ]

    if not metric_columns:
        raise ValueError("No numeric evaluation metrics found in main_comparison.csv.")

    methods = frame[method_col].astype(str)
    metrics = metric_columns

    fig, axes = plt.subplots(
        1, len(metrics),
        figsize=(5.2 * len(metrics), 4.8),
        squeeze=False,
    )

    for ax, metric in zip(axes[0], metrics):
        values = numeric_column(frame, metric)
        bars = ax.bar(
            methods,
            values,
            edgecolor="black",
            linewidth=0.6,
        )
        ax.set_title(metric.replace("_", " ").title())
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    fig.suptitle("DMCV-RAG Main Performance Comparison")
    fig.tight_layout()
    save_figure(fig, output_dir, "main_performance_comparison.png")


def plot_latency(output_dir: Path) -> None:
    frame = load_results("latency_comparison.csv")

    method_col = find_column(
        frame, ("method", "model", "system", "approach", "baseline")
    )
    latency_col = find_column(
        frame, ("latency", "latency_seconds", "mean_latency",
                "mean_latency_seconds", "time_seconds")
    )

    values = numeric_column(frame, latency_col)

    if (values < 0).any():
        raise ValueError("Latency values cannot be negative.")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.bar(
        frame[method_col].astype(str),
        values,
        edgecolor="black",
        linewidth=0.7,
    )

    ax.set_xlabel("Method")
    ax.set_ylabel("Latency (seconds)")
    ax.set_title("Inference Latency Comparison")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    save_figure(fig, output_dir, "latency_comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate DMCV-RAG performance figures."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    print("DMCV-RAG performance figure generation")
    print("Results:", RESULTS_DIR)
    print("Output:", output_dir)

    plot_main_comparison(output_dir)
    plot_latency(output_dir)

    print("Performance figure generation completed.")


if __name__ == "__main__":
    main()
