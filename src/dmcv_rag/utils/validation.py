"""
Input and data validation utilities for DMCV-RAG.
"""

from typing import Any, Dict, Iterable, List, Optional


class ValidationError(ValueError):
    """Raised when an input or data record fails validation."""


def validate_non_empty_string(
    value: Any,
    field_name: str,
) -> str:
    """Validate a required non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(
            f"{field_name} must be a non-empty string"
        )

    return value.strip()


def validate_positive_integer(
    value: Any,
    field_name: str,
    allow_zero: bool = False,
) -> int:
    """Validate a positive integer."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValidationError(
            f"{field_name} must be an integer"
        )

    minimum = 0 if allow_zero else 1

    if value < minimum:
        raise ValidationError(
            f"{field_name} must be >= {minimum}"
        )

    return value


def validate_probability(
    value: Any,
    field_name: str,
) -> float:
    """Validate a probability in the range [0, 1]."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValidationError(
            f"{field_name} must be numeric"
        )

    if not 0.0 <= float(value) <= 1.0:
        raise ValidationError(
            f"{field_name} must be between 0 and 1"
        )

    return float(value)


def validate_record(
    record: Dict[str, Any],
    required_fields: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Validate a generic dataset or prediction record."""
    if not isinstance(record, dict):
        raise ValidationError("Record must be a dictionary")

    fields = list(required_fields or [])

    for field in fields:
        if field not in record:
            raise ValidationError(
                f"Required record field is missing: {field}"
            )

    if "record_id" in record:
        validate_non_empty_string(
            record["record_id"],
            "record_id",
        )

    return record


def validate_dataset_record(
    record: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate a normalized DMCV-RAG dataset record."""
    validate_record(
        record,
        required_fields=[
            "record_id",
            "dataset",
            "split",
            "task_type",
            "inference",
            "supervision",
        ],
    )

    validate_non_empty_string(record["dataset"], "dataset")
    validate_non_empty_string(record["split"], "split")
    validate_non_empty_string(record["task_type"], "task_type")

    inference = record["inference"]
    supervision = record["supervision"]

    if not isinstance(inference, dict):
        raise ValidationError("inference must be a dictionary")

    if not isinstance(supervision, dict):
        raise ValidationError("supervision must be a dictionary")

    validate_non_empty_string(
        inference.get("input"),
        "inference.input",
    )

    return record


def validate_prediction_record(
    record: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate a benchmark prediction record."""
    validate_record(
        record,
        required_fields=["record_id", "prediction"],
    )

    validate_non_empty_string(
        record["record_id"],
        "record_id",
    )

    prediction = record["prediction"]

    if not isinstance(prediction, (str, dict, list)):
        raise ValidationError(
            "prediction must be a string, dictionary, or list"
        )

    if isinstance(prediction, str) and not prediction.strip():
        raise ValidationError("prediction cannot be empty")

    return record


def validate_evidence(
    evidence: Any,
) -> Dict[str, Any]:
    """Validate a retrieved evidence document."""
    if not isinstance(evidence, dict):
        raise ValidationError(
            "Evidence must be a dictionary"
        )

    evidence_id = (
        evidence.get("id")
        or evidence.get("record_id")
        or evidence.get("document_id")
    )

    validate_non_empty_string(
        evidence_id,
        "evidence.id",
    )

    content = (
        evidence.get("text")
        or evidence.get("content")
        or evidence.get("passage")
    )

    validate_non_empty_string(
        content,
        "evidence.content",
    )

    return evidence


def validate_evidence_list(
    evidence: Any,
    allow_empty: bool = True,
) -> List[Dict[str, Any]]:
    """Validate a collection of evidence documents."""
    if not isinstance(evidence, (list, tuple)):
        raise ValidationError(
            "Evidence collection must be a list or tuple"
        )

    if not evidence and not allow_empty:
        raise ValidationError(
            "Evidence collection cannot be empty"
        )

    validated = [
        validate_evidence(item)
        for item in evidence
    ]

    return validated


def validate_benchmark_name(name: str) -> str:
    """Validate a supported benchmark identifier."""
    supported = {
        "fever",
        "hotpotqa",
        "musique",
        "qasper",
        "ragtruth",
    }

    value = validate_non_empty_string(
        name,
        "benchmark",
    ).lower()

    if value not in supported:
        raise ValidationError(
            f"Unsupported benchmark: {value}. "
            f"Supported benchmarks: {sorted(supported)}"
        )

    return value


def validate_split(split: str) -> str:
    """Validate a dataset split."""
    supported = {"train", "validation", "test"}

    value = validate_non_empty_string(
        split,
        "split",
    ).lower()

    if value not in supported:
        raise ValidationError(
            f"Unsupported split: {value}"
        )

    return value
