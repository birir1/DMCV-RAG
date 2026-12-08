"""
DMCV-RAG benchmark data loader.

Loads normalized JSONL benchmark records using streaming iteration.
Preserves original annotations while providing a consistent interface
for retrieval, verification, generation, and evaluation.
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union


SUPPORTED_DATASETS = (
    "fever",
    "hotpotqa",
    "musique",
    "qasper",
    "ragtruth",
)

SUPPORTED_SPLITS = (
    "train",
    "validation",
    "test",
)


class DatasetLoadError(RuntimeError):
    """Raised when benchmark data cannot be loaded."""


class DatasetLoader:
    """Streaming loader for normalized DMCV-RAG benchmark datasets."""

    def __init__(
        self,
        data_dir: Union[str, Path] = "data/processed",
        validate: bool = True,
    ):
        self.project_root = Path(__file__).resolve().parents[3]
        self.data_dir = Path(data_dir)

        if not self.data_dir.is_absolute():
            self.data_dir = self.project_root / self.data_dir

        self.validate = validate

    @staticmethod
    def _validate_name(
        dataset: str,
        split: str,
    ) -> None:
        if dataset not in SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset '{dataset}'. "
                f"Supported datasets: {SUPPORTED_DATASETS}"
            )

        if split not in SUPPORTED_SPLITS:
            raise ValueError(
                f"Unsupported split '{split}'. "
                f"Supported splits: {SUPPORTED_SPLITS}"
            )

    def get_split_path(
        self,
        dataset: str,
        split: str,
    ) -> Path:
        """Return the JSONL path for a benchmark split."""
        self._validate_name(dataset, split)

        return self.data_dir / dataset / f"{split}.jsonl"

    @staticmethod
    def _validate_record(
        record: Any,
        line_number: int,
        file_path: Path,
    ) -> Dict[str, Any]:
        """Validate essential record structure without changing it."""
        if not isinstance(record, dict):
            raise DatasetLoadError(
                f"{file_path}:{line_number}: "
                "Expected a JSON object."
            )

        record_id = record.get("record_id")

        if not isinstance(record_id, str) or not record_id.strip():
            raise DatasetLoadError(
                f"{file_path}:{line_number}: "
                "Missing or invalid record_id."
            )

        inference = record.get("inference")

        if not isinstance(inference, dict):
            raise DatasetLoadError(
                f"{file_path}:{line_number}: "
                "Missing or invalid inference object."
            )

        if not isinstance(inference.get("input"), str):
            raise DatasetLoadError(
                f"{file_path}:{line_number}: "
                "Missing or invalid inference.input."
            )

        supervision = record.get("supervision")

        if supervision is not None and not isinstance(supervision, dict):
            raise DatasetLoadError(
                f"{file_path}:{line_number}: "
                "supervision must be an object or null."
            )

        return record

    def iter_records(
        self,
        dataset: str,
        split: str,
        limit: Optional[int] = None,
        skip_invalid: bool = False,
    ) -> Iterator[Dict[str, Any]]:
        """
        Stream records from a JSONL benchmark split.

        Args:
            dataset: Benchmark name.
            split: Dataset split.
            limit: Maximum number of valid records to yield.
            skip_invalid: Skip malformed JSON or structurally invalid
                records instead of raising an exception.

        Yields:
            Original normalized records without modifying annotations.
        """
        file_path = self.get_split_path(dataset, split)

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative or None")

        if limit == 0:
            return

        yielded = 0

        with file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                    if self.validate:
                        record = self._validate_record(
                            record,
                            line_number,
                            file_path,
                        )

                except (json.JSONDecodeError, DatasetLoadError) as exc:
                    if skip_invalid:
                        continue

                    raise DatasetLoadError(
                        f"Failed to load {file_path}, "
                        f"line {line_number}: {exc}"
                    ) from exc

                yield record
                yielded += 1

                if limit is not None and yielded >= limit:
                    break

    def load_records(
        self,
        dataset: str,
        split: str,
        limit: Optional[int] = None,
        skip_invalid: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Load a split into memory.

        Use iter_records for large benchmark files.
        """
        return list(
            self.iter_records(
                dataset=dataset,
                split=split,
                limit=limit,
                skip_invalid=skip_invalid,
            )
        )

    def count_records(
        self,
        dataset: str,
        split: str,
    ) -> int:
        """Count non-empty JSONL records without retaining them."""
        file_path = self.get_split_path(dataset, split)

        if not file_path.is_file():
            raise FileNotFoundError(file_path)

        with file_path.open("r", encoding="utf-8") as file:
            return sum(
                1
                for line in file
                if line.strip()
            )

    def get_metadata(
        self,
        record: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Extract common metadata without altering the original record."""
        inference = record.get("inference") or {}
        supervision = record.get("supervision") or {}

        return {
            "record_id": record.get("record_id"),
            "dataset": record.get("dataset"),
            "split": record.get("split"),
            "task_type": record.get("task_type"),
            "input": inference.get("input"),
            "candidate": inference.get("candidate"),
            "reference": supervision.get("reference"),
            "labels": supervision.get("labels"),
            "answerable": supervision.get("answerable"),
            "source_reference": supervision.get("source_reference"),
        }

    def get_context_units(
        self,
        record: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Return textual retrieval context from a record.

        Supports string and dictionary context units.
        Does not convert annotation-only evidence IDs into passages.
        """
        inference = record.get("inference") or {}
        raw_units = inference.get("context_units") or []

        if not isinstance(raw_units, list):
            return []

        output = []

        for index, unit in enumerate(raw_units):
            if isinstance(unit, str):
                text = unit.strip()

                if text:
                    output.append({
                        "id": f"{record.get('record_id')}_context_{index}",
                        "text": text,
                        "source_record_id": record.get("record_id"),
                    })

                continue

            if not isinstance(unit, dict):
                continue

            content = (
                unit.get("text")
                or unit.get("content")
                or unit.get("passage")
            )

            if not isinstance(content, str) or not content.strip():
                continue

            normalized = dict(unit)
            normalized["text"] = content.strip()

            normalized.setdefault(
                "id",
                f"{record.get('record_id')}_context_{index}",
            )

            normalized.setdefault(
                "source_record_id",
                record.get("record_id"),
            )

            output.append(normalized)

        return output

    def get_evidence_units(
        self,
        record: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Extract textual evidence annotations.

        Evidence IDs without textual content are retained as metadata
        but are not treated as retrievable evidence passages.
        """
        supervision = record.get("supervision") or {}
        raw_units = supervision.get("evidence_units") or []

        if not isinstance(raw_units, list):
            return []

        output = []

        for index, unit in enumerate(raw_units):
            if isinstance(unit, str):
                text = unit.strip()

                if text:
                    output.append({
                        "id": f"{record.get('record_id')}_evidence_{index}",
                        "text": text,
                    })

                continue

            if not isinstance(unit, dict):
                continue

            normalized = dict(unit)

            content = (
                unit.get("text")
                or unit.get("content")
                or unit.get("passage")
            )

            if isinstance(content, str) and content.strip():
                normalized["text"] = content.strip()
                output.append(normalized)

        return output

    def get_retrieval_documents(
        self,
        dataset: str,
        split: str = "train",
        limit: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        Yield textual documents suitable for dense retrieval indexing.

        Only existing textual context is indexed. Annotation-only
        evidence identifiers are never converted into fabricated text.
        """
        for record in self.iter_records(
            dataset=dataset,
            split=split,
            limit=limit,
        ):
            for context in self.get_context_units(record):
                document = dict(context)

                document.setdefault(
                    "dataset",
                    dataset,
                )

                document.setdefault(
                    "split",
                    split,
                )

                yield document

    def get_statistics(
        self,
        dataset: str,
        split: str,
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Calculate basic record and annotation statistics."""
        from collections import Counter

        total = 0
        with_context = 0
        with_evidence = 0
        with_candidate = 0
        with_reference = 0
        task_types = Counter()
        labels = Counter()

        for record in self.iter_records(
            dataset=dataset,
            split=split,
            limit=limit,
            skip_invalid=True,
        ):
            total += 1

            if self.get_context_units(record):
                with_context += 1

            if self.get_evidence_units(record):
                with_evidence += 1

            metadata = self.get_metadata(record)

            if metadata["candidate"]:
                with_candidate += 1

            if metadata["reference"] is not None:
                with_reference += 1

            if metadata["task_type"]:
                task_types[str(metadata["task_type"])] += 1

            label_data = metadata["labels"]

            if isinstance(label_data, dict):
                for key, value in label_data.items():
                    if value is not None:
                        labels[f"{key}={value}"] += 1

            elif label_data is not None:
                labels[str(label_data)] += 1

        return {
            "dataset": dataset,
            "split": split,
            "records_loaded": total,
            "records_with_context": with_context,
            "records_with_evidence_text": with_evidence,
            "records_with_candidate": with_candidate,
            "records_with_reference": with_reference,
            "task_types": dict(task_types),
            "labels": dict(labels),
        }


def load_dataset(
    dataset: str,
    split: str,
    data_dir: Union[str, Path] = "data/processed",
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Convenience function for loading a benchmark split."""
    loader = DatasetLoader(data_dir=data_dir)

    return loader.load_records(
        dataset=dataset,
        split=split,
        limit=limit,
    )


def iter_dataset(
    dataset: str,
    split: str,
    data_dir: Union[str, Path] = "data/processed",
    limit: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Convenience function for streaming a benchmark split."""
    loader = DatasetLoader(data_dir=data_dir)

    yield from loader.iter_records(
        dataset=dataset,
        split=split,
        limit=limit,
    )
