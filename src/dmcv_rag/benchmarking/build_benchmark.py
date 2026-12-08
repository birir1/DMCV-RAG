"""
Reproducible benchmark manifest construction for DMCV-RAG.

Uses existing prepared dataset splits without resampling or moving
examples between train, validation, and test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from dmcv_rag.benchmarking.dataset_adapters import (
    SUPPORTED_DATASETS,
    load_dataset,
)


DEFAULT_DATASETS = sorted(SUPPORTED_DATASETS)
DEFAULT_SPLITS = ("train", "validation", "test")


def sha256_file(path: Path) -> str:
    """Calculate a file's SHA-256 checksum incrementally."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _record_identity(record: Dict[str, Any], index: int) -> str:
    """Return a stable identity for duplicate checking."""
    example_id = record.get("example_id")

    if example_id is not None:
        return str(example_id)

    raw = json.dumps(
        record.get("raw_record", record),
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def inspect_split(
    dataset: str,
    split: str,
    root: Path,
) -> Dict[str, Any]:
    """Inspect a prepared split and calculate integrity metadata."""
    path = root / dataset / f"{split}.jsonl"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing prepared split: {path}"
        )

    records = load_dataset(
        dataset_name=dataset,
        split=split,
        root=root,
    )

    identities = [
        _record_identity(record, index)
        for index, record in enumerate(records)
    ]

    duplicate_ids = sorted({
        identity
        for identity in identities
        if identities.count(identity) > 1
    })

    missing_ids = sum(
        record.get("example_id") is None
        for record in records
    )

    return {
        "path": str(path),
        "count": len(records),
        "sha256": sha256_file(path),
        "missing_ids": missing_ids,
        "duplicate_ids": duplicate_ids,
        "valid": (
            len(records) > 0
            and len(duplicate_ids) == 0
        ),
    }


def build_dataset_manifest(
    dataset: str,
    root: Path,
    splits: tuple = DEFAULT_SPLITS,
) -> Dict[str, Any]:
    """Build metadata for all requested splits of one dataset."""
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")

    split_info = {}

    for split in splits:
        if split not in DEFAULT_SPLITS:
            raise ValueError(f"Unsupported split: {split}")

        split_info[split] = inspect_split(
            dataset=dataset,
            split=split,
            root=root,
        )

    # Check for cross-split identity overlap.
    split_ids = {}

    for split in splits:
        records = load_dataset(
            dataset_name=dataset,
            split=split,
            root=root,
        )
        split_ids[split] = {
            _record_identity(record, index)
            for index, record in enumerate(records)
        }

    overlaps = []

    split_names = list(split_ids)

    for i, first in enumerate(split_names):
        for second in split_names[i + 1:]:
            common = split_ids[first] & split_ids[second]

            if common:
                overlaps.append({
                    "first_split": first,
                    "second_split": second,
                    "overlap_count": len(common),
                    "examples": sorted(common)[:20],
                })

    return {
        "dataset": dataset,
        "splits": split_info,
        "cross_split_overlaps": overlaps,
        "total_examples": sum(
            info["count"] for info in split_info.values()
        ),
        "valid": (
            all(info["valid"] for info in split_info.values())
            and len(overlaps) == 0
        ),
    }


def build_benchmark(
    data_root: str = "data/processed",
    output_path: str = "artifacts/manifests/benchmark_manifest.json",
    datasets: Optional[List[str]] = None,
    splits: tuple = DEFAULT_SPLITS,
) -> Dict[str, Any]:
    """Build and save the complete benchmark manifest."""
    root = Path(data_root)
    selected_datasets = datasets or DEFAULT_DATASETS

    unknown = set(selected_datasets) - SUPPORTED_DATASETS
    if unknown:
        raise ValueError(
            f"Unsupported datasets requested: {sorted(unknown)}"
        )

    dataset_manifests = {}

    for dataset in selected_datasets:
        print(f"[Benchmark] Inspecting {dataset}...")

        dataset_manifests[dataset] = build_dataset_manifest(
            dataset=dataset,
            root=root,
            splits=splits,
        )

    manifest = {
        "benchmark_name": "DMCV-RAG",
        "benchmark_version": "prepared_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_root": str(root),
        "datasets": dataset_manifests,
        "valid": all(
            item["valid"]
            for item in dataset_manifests.values()
        ),
    }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"[Benchmark] Manifest saved: {destination}")
    print(f"[Benchmark] Overall integrity: {manifest['valid']}")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the DMCV-RAG benchmark manifest."
    )
    parser.add_argument(
        "--data-root",
        default="data/processed",
    )
    parser.add_argument(
        "--output",
        default="artifacts/manifests/benchmark_manifest.json",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        choices=DEFAULT_DATASETS,
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_SPLITS),
        choices=list(DEFAULT_SPLITS),
    )

    args = parser.parse_args()

    manifest = build_benchmark(
        data_root=args.data_root,
        output_path=args.output,
        datasets=args.datasets,
        splits=tuple(args.splits),
    )

    if not manifest["valid"]:
        raise SystemExit(
            "Benchmark integrity checks failed. Inspect the manifest."
        )


if __name__ == "__main__":
    main()
