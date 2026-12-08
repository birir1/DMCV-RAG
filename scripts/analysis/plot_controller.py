#!/usr/bin/env python3
"""Generate DMCV-RAG dynamic-controller figures from experiment result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "figures"


def load_csv(path: Path, required_columns: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required result file not found: {path}")

    frame = pd.read_csv(path)

    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {sorted(missing)}. "
            f"Available columns: {list(frame.columns)}"
        )

    if frame.empty:
        raise ValueError(f"{path.name} contains no data.")

    return frame


def save_figure(fig: plt.Figure, filename: str, dpi: int = 300) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT_DIR / filename
    fig.savefig(destination, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {destination.relative_to(PROJECT_ROOT)}")


def plot_decision_regions() -> None:
    path = RESULTS_DIR / "controller_decision_regions.csv"
    frame = load_csv(
        path,
        {"risk_score", "decision"},
    )

    frame["risk_score"] = pd.to_numeric(frame["risk_score"], errors="coerce")
    frame = frame.dropna(subset=["risk_score", "decision"])

    if frame.empty:
        raise ValueError("No valid controller decision-region observations.")

    fig, ax = plt.subplots(figsize=(8, 4.8))

    decisions = sorted(frame["decision"].astype(str).unique())
    for decision in decisions:
        subset = frame[frame["decision"].astype(str) == decision]
        ax.scatter(
            subset["risk_score"],
            [decision] * len(subset),
            label=decision,
            s=55,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.4,
        )

    ax.set_xlabel("Estimated risk score")
    ax.set_ylabel("Controller decision")
    ax.set_title("Dynamic Controller Decision Regions")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(title="Decision", frameon=False)
    save_figure(fig, "controller_decision_regions.png")


def plot_agent_invocations() -> None:
    path = RESULTS_DIR / "agent_invocation_rates.csv"
    frame = load_csv(path, {"agent", "invocation_rate"})

    frame["invocation_rate"] = pd.to_numeric(
        frame["invocation_rate"], errors="coerce"
    )
    frame = frame.dropna(subset=["invocation_rate"])

    if frame.empty:
        raise ValueError("No valid agent invocation-rate observations.")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.bar(
        frame["agent"].astype(str),
        frame["invocation_rate"],
        edgecolor="black",
        linewidth=0.7,
    )

    ax.set_xlabel("Agent")
    ax.set_ylabel("Invocation rate")
    ax.set_title("DMCV-RAG Agent Invocation Rates")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, value in zip(bars, frame["invocation_rate"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    save_figure(fig, "agent_invocation_rates.png")


def plot_thresholds() -> None:
    path = RESULTS_DIR / "controller_thresholds.json"
    if not path.exists():
        raise FileNotFoundError(f"Required result file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(data, dict) or not data:
        raise ValueError("Controller threshold file must contain a non-empty object.")

    numeric = {}
    for key, value in data.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric[str(key)] = float(value)

    if not numeric:
        print("Skipping threshold plot: no numeric threshold fields found.")
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.bar(
        list(numeric.keys()),
        list(numeric.values()),
        edgecolor="black",
        linewidth=0.7,
    )

    ax.set_ylabel("Threshold value")
    ax.set_title("Dynamic Controller Configuration Thresholds")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, value in zip(bars, numeric.values()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    save_figure(fig, "controller_thresholds.png")


def main() -> None:
    global OUTPUT_DIR

    parser = argparse.ArgumentParser(
        description="Generate DMCV-RAG controller figures."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for generated figures.",
    )
    args = parser.parse_args()

    OUTPUT_DIR = args.output_dir.resolve()

    print("DMCV-RAG controller figure generation")
    print("Results:", RESULTS_DIR)
    print("Output:", OUTPUT_DIR)

    plot_decision_regions()
    plot_agent_invocations()
    plot_thresholds()

    print("Controller figure generation completed.")


if __name__ == "__main__":
    main()
