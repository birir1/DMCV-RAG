"""Adapters for the normalized DMCV-RAG benchmark datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


SUPPORTED_DATASETS = (
    "fever",
    "hotpotqa",
    "musique",
    "qasper",
    "ragtruth",
)


def _as_text(value: Any) -> Optional[str]:
    """Convert supported values to text without inventing missing content."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    if isinstance(value, (int, float, bool)):
        return str(value)
    return None


def _flatten_evidence(value: Any) -> List[str]:
    """Extract evidence text from nested evidence structures."""
    output: List[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, str):
            text = item.strip()
            if text:
                output.append(text)
        elif isinstance(item, dict):
            text = _as_text(item.get("text"))
            if text:
                output.append(text)
            else:
                for key, child in item.items():
                    if key in {"units", "evidence", "sentences"}:
                        visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)

    # Preserve order while removing exact duplicates.
    return list(dict.fromkeys(output))


def _qasper_answers(reference: Any) -> List[Dict[str, Any]]:
    """Normalize QASPER's multiple annotator answers without losing them."""
    if not isinstance(reference, list):
        return []

    answers = []
    for annotation in reference:
        if not isinstance(annotation, dict):
            continue

        answer = annotation.get("answer", {})
        if not isinstance(answer, dict):
            continue

        spans = answer.get("extractive_spans") or []
        evidence = answer.get("evidence") or []
        highlighted = answer.get("highlighted_evidence") or []

        answers.append({
            "unanswerable": answer.get("unanswerable"),
            "extractive_spans": [
                text for item in spans
                if (text := _as_text(item)) is not None
            ],
            "yes_no": answer.get("yes_no"),
            "free_form_answer": _as_text(
                answer.get("free_form_answer")
            ),
            "evidence": _flatten_evidence(evidence),
            "highlighted_evidence": _flatten_evidence(highlighted),
            "annotation_id": annotation.get("annotation_id"),
            "worker_id": annotation.get("worker_id"),
        })

    return answers


class DatasetAdapter:
    """Normalize one DMCV-RAG dataset record into a common representation."""

    def __init__(self, dataset: str):
        dataset = dataset.lower().strip()
        if dataset not in SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset '{dataset}'. "
                f"Supported datasets: {SUPPORTED_DATASETS}"
            )
        self.dataset = dataset

    def adapt(self, record: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(record, dict):
            raise TypeError("Each dataset record must be a JSON object.")

        inference = record.get("inference") or {}
        supervision = record.get("supervision") or {}
        provenance = record.get("provenance") or {}
        labels = supervision.get("labels") or {}

        if not isinstance(inference, dict):
            inference = {}
        if not isinstance(supervision, dict):
            supervision = {}
        if not isinstance(provenance, dict):
            provenance = {}
        if not isinstance(labels, dict):
            labels = {}

        record_id = (
            record.get("record_id")
            or provenance.get("source_id")
            or record.get("id")
        )

        question = _as_text(inference.get("input"))
        candidate = _as_text(inference.get("candidate"))

        context_units = inference.get("context_units") or []
        context = _flatten_evidence(context_units)

        reference = supervision.get("reference")
        answer = None
        answers: List[Dict[str, Any]] = []
        label = None
        evidence: List[str] = []

        if self.dataset == "fever":
            answer = _as_text(reference)
            label = _as_text(labels.get("label"))
            evidence = _flatten_evidence(
                supervision.get("evidence_groups")
            )
            if not evidence:
                evidence = _flatten_evidence(
                    supervision.get("evidence_units")
                )

        elif self.dataset in {"hotpotqa", "musique"}:
            # These prepared records may not contain gold answers.
            # Keep answer=None rather than deriving an answer from context.
            answer = _as_text(reference)
            evidence = _flatten_evidence(
                supervision.get("evidence_units")
            )
            if not evidence:
                evidence = _flatten_evidence(
                    supervision.get("evidence_groups")
                )

        elif self.dataset == "qasper":
            answers = _qasper_answers(reference)

            valid_answers = []
            for item in answers:
                if item.get("unanswerable") is True:
                    continue

                valid_answers.extend(item["extractive_spans"])

                free_form = item.get("free_form_answer")
                if free_form:
                    valid_answers.append(free_form)

            # Keep all annotator responses. The first available response
            # provides a convenient scalar target for generic evaluators.
            answer = valid_answers[0] if valid_answers else None

            evidence = []
            for item in answers:
                evidence.extend(item["evidence"])
                evidence.extend(item["highlighted_evidence"])

            evidence = list(dict.fromkeys(evidence))
            if not evidence:
                evidence = _flatten_evidence(
                    supervision.get("evidence_units")
                )

        elif self.dataset == "ragtruth":
            # RAGTruth evaluates a supplied candidate against its source.
            # The candidate is not treated as a gold reference answer.
            answer = None
            label = labels.get("has_hallucination_annotations")
            evidence = _flatten_evidence(
                supervision.get("evidence_units")
            )

        hallucination_spans = supervision.get("hallucination_spans") or []

        normalized = {
            "id": str(record_id) if record_id is not None else None,
            "record_id": str(record_id) if record_id is not None else None,
            "dataset": self.dataset,
            "split": record.get("split"),
            "task_type": record.get("task_type"),
            "question": question,
            "answer": answer,
            "answers": answers,
            "label": label,
            "candidate": candidate,
            "context": context,
            "evidence": evidence,
            "evidence_units": supervision.get("evidence_units") or [],
            "evidence_groups": supervision.get("evidence_groups") or [],
            "hallucination_spans": hallucination_spans,
            "answerable": supervision.get("answerable"),
            "labels": labels,
            "provenance": provenance,
            "processing": record.get("processing") or {},
            "token_measurements": record.get("token_measurements") or {},
            "raw_record": record,
        }

        if not normalized["id"]:
            raise ValueError(
                f"{self.dataset}: record has no record_id or source_id."
            )

        if not normalized["question"]:
            raise ValueError(
                f"{self.dataset}: inference.input is missing or empty "
                f"for record {normalized['id']}."
            )

        return normalized

    def adapt_many(
        self,
        records: Iterable[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        return [self.adapt(record) for record in records]

    def load_jsonl(
        self,
        path: str | Path,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        records: List[Dict[str, Any]] = []

        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue

                try:
                    raw_record = json.loads(line)
                    records.append(self.adapt(raw_record))
                except Exception as exc:
                    raise ValueError(
                        f"Failed to adapt {path}, line {line_number}: {exc}"
                    ) from exc

                if limit is not None and len(records) >= limit:
                    break

        return records


def get_adapter(dataset: str) -> DatasetAdapter:
    return DatasetAdapter(dataset)


def load_dataset(
    dataset: Optional[str] = None,
    split: str = "test",
    root: str | Path = "data/processed",
    limit: Optional[int] = None,
    dataset_name: Optional[str] = None,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Load a prepared split; supports both dataset and dataset_name."""
    dataset = dataset or dataset_name

    if dataset is None:
        raise ValueError("A dataset name must be provided.")

    if "data_root" in kwargs:
        root = kwargs.pop("data_root")

    if kwargs:
        raise TypeError(
            f"Unexpected load_dataset arguments: {sorted(kwargs)}"
        )

    dataset = dataset.lower().strip()
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")

    path = Path(root) / dataset / f"{split}.jsonl"
    return get_adapter(dataset).load_jsonl(path, limit=limit)
