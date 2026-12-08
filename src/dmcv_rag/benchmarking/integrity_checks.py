"""Integrity validation for DMCV-RAG benchmark datasets."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


SUPPORTED_SPLITS = ("train", "validation", "test")


def _canonical_hash(record: Dict[str, Any]) -> str:
    """Stable hash of a complete JSON record."""
    payload = json.dumps(
        record,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _record_id(record: Dict[str, Any]) -> Optional[str]:
    """Resolve the normalized dataset record identifier."""
    value = record.get("record_id") or record.get("id")

    if value is None:
        provenance = record.get("provenance") or {}
        if isinstance(provenance, dict):
            value = provenance.get("source_id")

    return str(value) if value is not None else None


def inspect_jsonl(path: str | Path) -> Dict[str, Any]:
    """Inspect one JSONL file for parsing and record-level integrity."""
    path = Path(path)

    report: Dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "count": 0,
        "valid_json": True,
        "malformed_lines": [],
        "missing_ids": [],
        "missing_questions": [],
        "duplicate_ids": [],
        "duplicate_records": [],
        "valid": False,
    }

    if not path.is_file():
        report["error"] = "File does not exist."
        return report

    seen_ids: Set[str] = set()
    seen_hashes: Set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                report["valid_json"] = False
                report["malformed_lines"].append({
                    "line": line_number,
                    "error": str(exc),
                })
                continue

            if not isinstance(record, dict):
                report["malformed_lines"].append({
                    "line": line_number,
                    "error": "Record is not a JSON object.",
                })
                report["valid_json"] = False
                continue

            report["count"] += 1

            identifier = _record_id(record)
            if identifier is None:
                report["missing_ids"].append(line_number)
            elif identifier in seen_ids:
                report["duplicate_ids"].append({
                    "line": line_number,
                    "record_id": identifier,
                })
            else:
                seen_ids.add(identifier)

            inference = record.get("inference") or {}
            question = (
                inference.get("input")
                if isinstance(inference, dict)
                else None
            )

            if not isinstance(question, str) or not question.strip():
                report["missing_questions"].append(line_number)

            digest = _canonical_hash(record)
            if digest in seen_hashes:
                report["duplicate_records"].append(line_number)
            else:
                seen_hashes.add(digest)

    report["valid"] = (
        report["exists"]
        and report["count"] > 0
        and report["valid_json"]
        and not report["missing_ids"]
        and not report["missing_questions"]
        and not report["duplicate_ids"]
        and not report["duplicate_records"]
    )

    return report


def check_split_leakage(
    root: str | Path,
    dataset: str,
    splits: tuple[str, ...] = SUPPORTED_SPLITS,
) -> Dict[str, Any]:
    """Check record-ID and exact-record overlap between dataset splits."""
    root = Path(root)
    dataset_dir = root / dataset

    split_ids: Dict[str, Set[str]] = {}
    split_hashes: Dict[str, Set[str]] = {}
    missing_files: List[str] = []

    for split in splits:
        path = dataset_dir / f"{split}.jsonl"

        if not path.is_file():
            missing_files.append(str(path))
            continue

        ids: Set[str] = set()
        hashes: Set[str] = set()

        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if not isinstance(record, dict):
                    continue

                identifier = _record_id(record)
                if identifier is not None:
                    ids.add(identifier)

                hashes.add(_canonical_hash(record))

        split_ids[split] = ids
        split_hashes[split] = hashes

    overlaps = []
    split_names = list(split_ids)

    for index, first in enumerate(split_names):
        for second in split_names[index + 1:]:
            shared_ids = split_ids[first] & split_ids[second]
            shared_records = split_hashes[first] & split_hashes[second]

            overlaps.append({
                "splits": [first, second],
                "shared_id_count": len(shared_ids),
                "shared_record_count": len(shared_records),
                "shared_ids_sample": sorted(shared_ids)[:10],
            })

    no_overlap = all(
        item["shared_id_count"] == 0
        and item["shared_record_count"] == 0
        for item in overlaps
    )

    return {
        "dataset": dataset,
        "splits_checked": list(split_ids),
        "missing_files": missing_files,
        "overlaps": overlaps,
        "no_overlap": no_overlap,
        "valid": not missing_files and no_overlap,
    }


def run_integrity_checks(
    dataset: str,
    root: str | Path = "data/processed",
    splits: tuple[str, ...] = SUPPORTED_SPLITS,
) -> Dict[str, Any]:
    """Run record-level and cross-split integrity checks."""
    root = Path(root)
    split_reports = {}

    for split in splits:
        path = root / dataset / f"{split}.jsonl"
        split_reports[split] = inspect_jsonl(path)

    leakage_report = check_split_leakage(
        root=root,
        dataset=dataset,
        splits=splits,
    )

    all_splits_valid = all(
        report["valid"]
        for report in split_reports.values()
    )

    return {
        "dataset": dataset,
        "splits": split_reports,
        "leakage": leakage_report,
        "valid": all_splits_valid and leakage_report["valid"],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate DMCV-RAG benchmark dataset integrity."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--root", default="data/processed")
    args = parser.parse_args()

    result = run_integrity_checks(
        dataset=args.dataset,
        root=args.root,
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("\nINTEGRITY:", "PASSED" if result["valid"] else "FAILED")
