#!/usr/bin/env python3
"""Run all DMCV-RAG paper figure-generation scripts."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = PROJECT_ROOT / "scripts" / "analysis"

SCRIPTS = [
    "plot_controller.py",
    "plot_performance.py",
    "plot_ablation.py",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate all DMCV-RAG experiment figures."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "figures",
        help="Directory where generated figures will be saved.",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Continue when a figure script fails because its input is unavailable.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("DMCV-RAG PAPER FIGURE GENERATION")
    print("=" * 65)
    print("Project:", PROJECT_ROOT)
    print("Output:", output_dir)

    failures = []

    for script_name in SCRIPTS:
        script_path = ANALYSIS_DIR / script_name

        if not script_path.is_file():
            failures.append((script_name, "script not found"))
            print(f"\n[FAILED] {script_name}: script not found")
            continue

        print(f"\n[RUNNING] {script_name}")

        command = [
            sys.executable,
            str(script_path),
            "--output-dir",
            str(output_dir),
        ]

        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=False,
        )

        if result.returncode != 0:
            failures.append(
                (script_name, f"exit code {result.returncode}")
            )
            print(f"[FAILED] {script_name}")
            if not args.skip_missing:
                break
        else:
            print(f"[PASSED] {script_name}")

    print("\n" + "=" * 65)
    print("FIGURE GENERATION SUMMARY")
    print("=" * 65)

    generated = sorted(output_dir.glob("*.png"))
    for path in generated:
        print(f"{path.name}: {path.stat().st_size:,} bytes")

    if failures:
        print("\nFailures:")
        for script_name, reason in failures:
            print(f"- {script_name}: {reason}")
        return 1

    print(f"\nAll {len(SCRIPTS)} figure scripts completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
