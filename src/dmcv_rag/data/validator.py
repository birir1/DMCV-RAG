"""
Dataset-level validation utilities for DMCV-RAG.

Validates normalized benchmark JSONL files, record schemas,
identifiers, labels, evidence fields, and split integrity.

The validator streams records to avoid loading large datasets
into memory.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from dmcv_rag.utils.io import write_json


EXPECTED_TASK_TYPES = {
    "fever": "claim_verification",
    "hotpotqa": "multi_hop_question_answering",
    "musique": "multi_hop_question_answering",
    "qasper": "scientific_question_answering",
    "ragtruth": "hallucination_detection",
}

EXPECTED_SPLITS = ("train", "validation", "test")

REQUIRED_FIELDS = (
    "record_id",
    "dataset",
    "split",
    "task_type",
    "inference",
    "supervision",
)


class DatasetValidationError(ValueError):
    """Raised when dataset validation fails."""


class DatasetValidator:
    """Validate normalized DMCV-RAG benchmark datasets."""

    def __init__(
        self,
        data_dir: str = "data/processed",
        max_errors: int = 100,
    ):
        if max_errors < 1:
            raise ValueError("max_errors must be positive")

        self.project_root = Path(__file__).resolve().parents[3]
        self.data_dir = Path(data_dir)

        if not self.data_dir.is_absolute():
            self.data_dir = self.project_root / self.data_dir

        self.max_errors = max_errors

    @staticmethod
    def _is_non_empty_string(value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    @staticmethod
    def _validate_context_units(value: Any) -> Optional[str]:
        if value is None:
            return None

        if not isinstance(value, list):
            return "inference.context_units must be a list"

        for index, unit in enumerate(value):
            if isinstance(unit, str):
                if not unit.strip():
                    return f"context_units[{index}] is empty"
                continue

            if isinstance(unit, dict):
                content = (
                    unit.get("text")
                    or unit.get("content")
                    or unit.get("passage")
                )

                if not isinstance(content, str) or not content.strip():
                    return (
                        f"context_units[{index}] has no non-empty "
                        "text, content, or passage field"
                    )
                continue

            return (
                f"context_units[{index}] must be a string or dictionary"
            )

        return None

    @staticmethod
    def _validate_evidence_units(value: Any) -> Optional[str]:
        if value is None:
            return None

        if not isinstance(value, list):
            return "supervision.evidence_units must be a list"

        for index, unit in enumerate(value):
            if isinstance(unit, str):
                if not unit.strip():
                    return f"evidence_units[{index}] is empty"
                continue

            if isinstance(unit, dict):
                content = (
                    unit.get("text")
                    or unit.get("content")
                    or unit.get("passage")
                )

                evidence_id = (
                    unit.get("id")
                    or unit.get("record_id")
                    or unit.get("document_id")
                )

                if not (
                    isinstance(content, str) and content.strip()
                ) and not (
                    isinstance(evidence_id, str) and evidence_id.strip()
                ):
                    return (
                        f"evidence_units[{index}] has neither "
                        "textual content nor a valid evidence identifier"
                    )
                continue

            return (
                f"evidence_units[{index}] must be a string or dictionary"
            )

        return None

    def _validate_record(
        self,
        record: Any,
        dataset: str,
        split: str,
    ) -> List[str]:
        """Return validation errors for an individual record."""
        errors = []

        if not isinstance(record, dict):
            return ["record must be a JSON object"]

        for field in REQUIRED_FIELDS:
            if field not in record:
                errors.append(f"missing required field: {field}")

        if errors:
            return errors

        if not self._is_non_empty_string(record["record_id"]):
            errors.append("record_id must be a non-empty string")

        if record["dataset"] != dataset:
            errors.append(
                f"dataset mismatch: expected {dataset}, "
                f"got {record['dataset']!r}"
            )

        if record["split"] != split:
            errors.append(
                f"split mismatch: expected {split}, "
                f"got {record['split']!r}"
            )

        expected_task = EXPECTED_TASK_TYPES[dataset]

        if record["task_type"] != expected_task:
            errors.append(
                f"task_type mismatch: expected {expected_task}, "
                f"got {record['task_type']!r}"
            )

        inference = record["inference"]
        supervision = record["supervision"]

        if not isinstance(inference, dict):
            errors.append("inference must be a JSON object")
        else:
            input_text = inference.get("input")

            if not self._is_non_empty_string(input_text):
                errors.append(
                    "inference.input must be a non-empty string"
                )

            context_error = self._validate_context_units(
                inference.get("context_units")
            )

            if context_error:
                errors.append(context_error)

            candidate = inference.get("candidate")

            if candidate is not None and not isinstance(candidate, str):
                errors.append(
                    "inference.candidate must be a string or null"
                )

        if not isinstance(supervision, dict):
            errors.append("supervision must be a JSON object")
        else:
            labels = supervision.get("labels")

            if labels is not None and not isinstance(labels, dict):
                errors.append("supervision.labels must be an object")

            evidence_error = self._validate_evidence_units(
                supervision.get("evidence_units")
            )

            if evidence_error:
                errors.append(evidence_error)

            evidence_groups = supervision.get("evidence_groups")

            if (
                evidence_groups is not None
                and not isinstance(evidence_groups, list)
            ):
                errors.append(
                    "supervision.evidence_groups must be a list"
                )

            hallucination_spans = supervision.get("hallucination_spans")

            if (
                hallucination_spans is not None
                and not isinstance(hallucination_spans, list)
            ):
                errors.append(
                    "supervision.hallucination_spans must be a list"
                )

        return errors

    def validate_split(
        self,
        dataset: str,
        split: str,
    ) -> Dict[str, Any]:
        """Validate one dataset split using streaming JSONL reads."""
        if dataset not in EXPECTED_TASK_TYPES:
            raise ValueError(f"Unsupported dataset: {dataset}")

        if split not in EXPECTED_SPLITS:
            raise ValueError(f"Unsupported split: {split}")

        file_path = self.data_dir / dataset / f"{split}.jsonl"

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Dataset split not found: {file_path}"
            )

        record_count = 0
        valid_count = 0
        invalid_count = 0
        blank_lines = 0

        label_count = 0
        evidence_count = 0
        context_count = 0
        candidate_count = 0

        errors = []
        seen_ids = set()
        duplicate_ids = []

        with file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    blank_lines += 1
                    continue

                record_count += 1

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    invalid_count += 1

                    if len(errors) < self.max_errors:
                        errors.append({
                            "line": line_number,
                            "error": f"Invalid JSON: {exc.msg}",
                        })

                    continue

                record_errors = self._validate_record(
                    record,
                    dataset,
                    split,
                )

                if isinstance(record, dict):
                    record_id = record.get("record_id")

                    if self._is_non_empty_string(record_id):
                        if record_id in seen_ids:
                            duplicate_ids.append(record_id)
                            record_errors.append(
                                f"duplicate record_id: {record_id}"
                            )
                        else:
                            seen_ids.add(record_id)

                    inference = record.get("inference")
                    supervision = record.get("supervision")

                    if isinstance(inference, dict):
                        if inference.get("context_units"):
                            context_count += 1

                        if inference.get("candidate"):
                            candidate_count += 1

                    if isinstance(supervision, dict):
                        labels = supervision.get("labels")

                        if isinstance(labels, dict) and labels:
                            label_count += 1

                        evidence = supervision.get("evidence_units")

                        if isinstance(evidence, list) and evidence:
                            evidence_count += 1

                if record_errors:
                    invalid_count += 1

                    if len(errors) < self.max_errors:
                        errors.append({
                            "line": line_number,
                            "record_id": (
                                record.get("record_id")
                                if isinstance(record, dict)
                                else None
                            ),
                            "errors": record_errors,
                        })
                else:
                    valid_count += 1

        return {
            "dataset": dataset,
            "split": split,
            "file": str(file_path),
            "records": record_count,
            "valid_records": valid_count,
            "invalid_records": invalid_count,
            "blank_lines": blank_lines,
            "unique_record_ids": len(seen_ids),
            "duplicate_record_ids": len(duplicate_ids),
            "records_with_labels": label_count,
            "records_with_evidence": evidence_count,
            "records_with_context": context_count,
            "records_with_candidate": candidate_count,
            "validation_passed": (
                record_count > 0 and invalid_count == 0
            ),
            "errors": errors,
        }

    def validate_dataset(
        self,
        dataset: str,
    ) -> Dict[str, Any]:
        """Validate all three splits of one benchmark."""
        if dataset not in EXPECTED_TASK_TYPES:
            raise ValueError(f"Unsupported dataset: {dataset}")

        split_results = {}

        for split in EXPECTED_SPLITS:
            split_results[split] = self.validate_split(
                dataset,
                split,
            )

        total_records = sum(
            result["records"]
            for result in split_results.values()
        )

        total_invalid = sum(
            result["invalid_records"]
            for result in split_results.values()
        )

        total_duplicates = sum(
            result["duplicate_record_ids"]
            for result in split_results.values()
        )

        return {
            "dataset": dataset,
            "task_type": EXPECTED_TASK_TYPES[dataset],
            "total_records": total_records,
            "invalid_records": total_invalid,
            "duplicate_record_ids": total_duplicates,
            "splits": split_results,
            "validation_passed": (
                total_records > 0
                and total_invalid == 0
                and total_duplicates == 0
                and all(
                    result["validation_passed"]
                    for result in split_results.values()
                )
            ),
        }

    def validate_all(
        self,
        output_path: Optional[str] = (
            "data/interim/dataset_validation_report.json"
        ),
    ) -> Dict[str, Any]:
        """Validate all five benchmarks and optionally save a report."""
        results = {}

        for dataset in EXPECTED_TASK_TYPES:
            results[dataset] = self.validate_dataset(dataset)

        total_records = sum(
            result["total_records"]
            for result in results.values()
        )

        total_invalid = sum(
            result["invalid_records"]
            for result in results.values()
        )

        total_duplicates = sum(
            result["duplicate_record_ids"]
            for result in results.values()
        )

        report = {
            "data_directory": str(self.data_dir),
            "benchmarks": results,
            "summary": {
                "benchmark_count": len(results),
                "total_records": total_records,
                "invalid_records": total_invalid,
                "duplicate_record_ids": total_duplicates,
                "validation_passed": all(
                    result["validation_passed"]
                    for result in results.values()
                ),
            },
        }

        if output_path is not None:
            report_path = Path(output_path)

            if not report_path.is_absolute():
                report_path = self.project_root / report_path

            write_json(report, report_path)

        return report


def validate_dataset(
    dataset: str,
    data_dir: str = "data/processed",
) -> Dict[str, Any]:
    """Convenience function for validating one benchmark."""
    return DatasetValidator(data_dir=data_dir).validate_dataset(dataset)


def validate_all_datasets(
    data_dir: str = "data/processed",
    output_path: Optional[str] = (
        "data/interim/dataset_validation_report.json"
    ),
) -> Dict[str, Any]:
    """Convenience function for validating all benchmarks."""
    return DatasetValidator(data_dir=data_dir).validate_all(
        output_path=output_path
    )
