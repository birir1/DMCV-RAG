#!/usr/bin/env python3
"""
Validate and document the prepared DMCV-RAG benchmark datasets.

Expected structure:
    data/processed/
        fever/
            train.jsonl
            validation.jsonl
            test.jsonl
        hotpotqa/
            train.jsonl
            validation.jsonl
            test.jsonl
        musique/
            train.jsonl
            validation.jsonl
            test.jsonl
        qasper/
            train.jsonl
            validation.jsonl
            test.jsonl
        ragtruth/
            train.jsonl
            validation.jsonl
            test.jsonl

This script deliberately preserves the prepared JSONL records. It does not
invent source-specific field mappings or rewrite records whose preprocessing
semantics are not defined by the project specification.

Outputs:
    data/interim/preparation_manifest.json
    data/interim/dataset_summary.csv

The manifest contains record counts, file sizes, SHA-256 hashes, JSON
validation statistics, observed top-level fields, and duplicate information.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import tempfile

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_DATASETS = (
    "fever",
    "hotpotqa",
    "musique",
    "qasper",
    "ragtruth",
)

EXPECTED_SPLITS = (
    "train",
    "validation",
    "test",
)

LOGGER = logging.getLogger("dmcv_rag.prepare_datasets")


class DatasetValidationError(RuntimeError):
    """Raised when a prepared dataset fails validation."""


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file's SHA-256 digest without loading it into memory."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)

    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """
    Yield parsed JSON objects from a JSONL file.

    Every non-empty line must contain a JSON object. Arrays, strings,
    numbers, null values, and other JSON types are rejected because
    benchmark records are expected to be individual objects.
    """
    with path.open("r", encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            if not raw_line.strip():
                raise DatasetValidationError(
                    f"{path}: blank line at line {line_number}"
                )

            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(
                    f"{path}: invalid JSON at line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise DatasetValidationError(
                    f"{path}: expected a JSON object at line {line_number}, "
                    f"received {type(record).__name__}"
                )

            yield line_number, record


def identify_record_id(record: dict[str, Any]) -> tuple[str, str] | None:
    """
    Identify an explicit record identifier without inventing one.

    Different datasets use different identifier names. The original record
    is never changed. If no recognized identifier exists, None is returned.
    """
    candidate_fields = (
        "id",
        "_id",
        "example_id",
        "question_id",
        "claim_id",
        "query_id",
        "uid",
    )

    for field in candidate_fields:
        value = record.get(field)

        if value is not None and str(value).strip():
            return field, str(value)

    return None


def validate_jsonl(path: Path) -> dict[str, Any]:
    """
    Validate one JSONL split and collect its structural statistics.

    Duplicate IDs are counted within each split. Cross-split duplicate
    detection is performed separately when all splits have been read.
    """
    if not path.exists():
        raise DatasetValidationError(f"Missing dataset file: {path}")

    if not path.is_file():
        raise DatasetValidationError(f"Expected a file: {path}")

    if path.stat().st_size == 0:
        raise DatasetValidationError(f"Dataset file is empty: {path}")

    record_count = 0
    field_counts: Counter[str] = Counter()
    id_field_counts: Counter[str] = Counter()
    id_values: set[tuple[str, str]] = set()
    duplicate_ids = 0
    duplicate_lines = 0
    seen_line_hashes: set[str] = set()
    record_types: Counter[str] = Counter()

    for line_number, record in iter_jsonl(path):
        record_count += 1

        field_counts.update(record.keys())
        record_types["object"] += 1

        identifier = identify_record_id(record)

        if identifier is not None:
            id_field, id_value = identifier
            id_field_counts[id_field] += 1

            id_key = (id_field, id_value)

            if id_key in id_values:
                duplicate_ids += 1
            else:
                id_values.add(id_key)

        # Detect exact duplicate JSONL records without retaining the records.
        normalized_line = json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        line_hash = hashlib.sha256(
            normalized_line.encode("utf-8")
        ).hexdigest()

        if line_hash in seen_line_hashes:
            duplicate_lines += 1
        else:
            seen_line_hashes.add(line_hash)

        if record_count == 1:
            LOGGER.debug(
                "First record in %s has fields: %s",
                path,
                sorted(record.keys()),
            )

    if record_count == 0:
        raise DatasetValidationError(f"No records found in {path}")

    file_size = path.stat().st_size

    return {
        "path": str(path),
        "records": record_count,
        "size_bytes": file_size,
        "size_mb": round(file_size / (1024 * 1024), 3),
        "sha256": sha256_file(path),
        "top_level_fields": sorted(field_counts.keys()),
        "field_occurrences": dict(sorted(field_counts.items())),
        "identifier_field_occurrences": dict(
            sorted(id_field_counts.items())
        ),
        "records_with_identifiers": sum(id_field_counts.values())
        if id_field_counts
        else 0,
        "duplicate_identifier_count": duplicate_ids,
        "duplicate_record_count": duplicate_lines,
        "record_types": dict(record_types),
    }


def validate_dataset(
    dataset_name: str,
    processed_root: Path,
) -> dict[str, Any]:
    """Validate train, validation, and test splits for one dataset."""
    dataset_dir = processed_root / dataset_name

    if not dataset_dir.is_dir():
        raise DatasetValidationError(
            f"Missing dataset directory: {dataset_dir}"
        )

    LOGGER.info("Validating dataset: %s", dataset_name)

    split_results: dict[str, dict[str, Any]] = {}

    for split in EXPECTED_SPLITS:
        file_path = dataset_dir / f"{split}.jsonl"

        LOGGER.info("  Checking %s", file_path)
        split_results[split] = validate_jsonl(file_path)

    total_records = sum(
        result["records"] for result in split_results.values()
    )

    if total_records == 0:
        raise DatasetValidationError(
            f"Dataset {dataset_name} contains no records"
        )

    # Compare explicit identifiers across splits where the same identifier
    # field is available. This is diagnostic: different datasets may use
    # different identifier conventions.
    cross_split_ids: dict[str, dict[str, set[str]]] = {}

    for split, result in split_results.items():
        path = Path(result["path"])

        for _, record in iter_jsonl(path):
            identifier = identify_record_id(record)

            if identifier is None:
                continue

            field_name, identifier_value = identifier

            cross_split_ids.setdefault(
                field_name,
                {},
            ).setdefault(
                identifier_value,
                set(),
            ).add(split)

    cross_split_duplicates = []

    for field_name, identifiers in cross_split_ids.items():
        for identifier_value, splits in identifiers.items():
            if len(splits) > 1:
                cross_split_duplicates.append(
                    {
                        "identifier_field": field_name,
                        "identifier": identifier_value,
                        "splits": sorted(splits),
                    }
                )

    return {
        "dataset": dataset_name,
        "total_records": total_records,
        "splits": split_results,
        "cross_split_duplicate_identifier_count": len(
            cross_split_duplicates
        ),
        "cross_split_duplicate_identifiers": cross_split_duplicates,
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically to avoid leaving partial output files."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            json.dump(
                payload,
                temporary_file,
                indent=2,
                ensure_ascii=False,
            )
            temporary_file.write("\n")

        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def atomic_write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    """Write CSV atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            writer = csv.DictWriter(
                temporary_file,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)

        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def build_summary_rows(
    dataset_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build one summary row per dataset split."""
    rows = []

    for dataset_result in dataset_results:
        for split, result in dataset_result["splits"].items():
            rows.append(
                {
                    "dataset": dataset_result["dataset"],
                    "split": split,
                    "records": result["records"],
                    "size_bytes": result["size_bytes"],
                    "size_mb": result["size_mb"],
                    "sha256": result["sha256"],
                    "duplicate_identifier_count": result[
                        "duplicate_identifier_count"
                    ],
                    "duplicate_record_count": result[
                        "duplicate_record_count"
                    ],
                    "records_with_identifiers": result[
                        "records_with_identifiers"
                    ],
                    "top_level_fields": "|".join(
                        result["top_level_fields"]
                    ),
                }
            )

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the prepared DMCV-RAG JSONL benchmark datasets "
            "and generate a reproducibility manifest."
        )
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="DMCV-RAG project root (default: detected automatically).",
    )

    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help=(
            "Prepared dataset directory. Defaults to "
            "<project-root>/data/processed."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for the manifest and summary. Defaults to "
            "<project-root>/data/interim."
        ),
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=EXPECTED_DATASETS,
        default=list(EXPECTED_DATASETS),
        help="Datasets to validate. Defaults to all five benchmarks.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable detailed diagnostic logging.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    project_root = args.project_root.resolve()

    processed_dir = (
        args.processed_dir.resolve()
        if args.processed_dir
        else project_root / "data" / "processed"
    )

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else project_root / "data" / "interim"
    )

    LOGGER.info("DMCV-RAG dataset preparation validation")
    LOGGER.info("Project root: %s", project_root)
    LOGGER.info("Prepared data: %s", processed_dir)
    LOGGER.info("Output directory: %s", output_dir)

    if not processed_dir.is_dir():
        LOGGER.error(
            "Prepared data directory does not exist: %s",
            processed_dir,
        )
        return 1

    dataset_results = []

    try:
        for dataset_name in args.datasets:
            result = validate_dataset(
                dataset_name=dataset_name,
                processed_root=processed_dir,
            )
            dataset_results.append(result)

    except (DatasetValidationError, OSError) as exc:
        LOGGER.error("Dataset validation failed: %s", exc)
        return 1

    total_records = sum(
        result["total_records"] for result in dataset_results
    )

    total_bytes = sum(
        split_result["size_bytes"]
        for dataset_result in dataset_results
        for split_result in dataset_result["splits"].values()
    )

    manifest = {
        "project": "DMCV-RAG",
        "manifest_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "preparation_mode": "validate_existing_prepared_jsonl",
        "records_modified": False,
        "source_data_directory": str(processed_dir),
        "datasets": dataset_results,
        "dataset_count": len(dataset_results),
        "split_names": list(EXPECTED_SPLITS),
        "total_records": total_records,
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 3),
        "integrity": {
            "jsonl_files_validated": sum(
                len(result["splits"]) for result in dataset_results
            ),
            "sha256_recorded": True,
            "blank_lines_allowed": False,
            "non_object_json_records_allowed": False,
            "records_rewritten": False,
        },
        "notes": [
            (
                "The prepared JSONL records were validated and documented "
                "without modification."
            ),
            (
                "Source-specific transformations were not inferred because "
                "the project specification does not define their complete "
                "field mappings."
            ),
            (
                "Duplicate identifier findings are diagnostic and should "
                "be reviewed against each benchmark's identifier semantics."
            ),
        ],
    }

    summary_rows = build_summary_rows(dataset_results)

    manifest_path = output_dir / "preparation_manifest.json"
    summary_path = output_dir / "dataset_summary.csv"

    try:
        atomic_write_json(manifest_path, manifest)

        atomic_write_csv(
            summary_path,
            summary_rows,
            fieldnames=[
                "dataset",
                "split",
                "records",
                "size_bytes",
                "size_mb",
                "sha256",
                "duplicate_identifier_count",
                "duplicate_record_count",
                "records_with_identifiers",
                "top_level_fields",
            ],
        )

    except OSError as exc:
        LOGGER.error("Could not write preparation outputs: %s", exc)
        return 1

    print()
    print("=" * 76)
    print("DMCV-RAG DATASET VALIDATION SUMMARY")
    print("=" * 76)

    print(
        f"{'DATASET':<12}"
        f"{'TRAIN':>12}"
        f"{'VALIDATION':>14}"
        f"{'TEST':>12}"
        f"{'TOTAL':>12}"
    )

    print("-" * 76)

    for result in dataset_results:
        splits = result["splits"]

        print(
            f"{result['dataset']:<12}"
            f"{splits['train']['records']:>12,}"
            f"{splits['validation']['records']:>14,}"
            f"{splits['test']['records']:>12,}"
            f"{result['total_records']:>12,}"
        )

    print("-" * 76)
    print(f"Total records: {total_records:,}")
    print(f"Total prepared data: {total_bytes / (1024 * 1024):,.2f} MB")
    print(f"Manifest: {manifest_path}")
    print(f"Summary:  {summary_path}")
    print()
    print("All requested JSONL files passed structural validation.")
    print("Original dataset files were not modified.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
