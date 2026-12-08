#!/usr/bin/env python3
"""
DMCV-RAG evaluation.

Evaluates saved model predictions against prepared benchmark references.

Prediction input:
    JSONL file containing one record per evaluated example.

Required prediction fields:
    record_id
    prediction

Optional prediction fields:
    dataset
    benchmark_version
    seed
    latency_seconds
    abstained
    retrieved_context
    evidence
    faithfulness_score

The evaluator does not generate predictions and does not substitute
manuscript-reported results for measured results.

Metrics:
    - Exact Match
    - Token-level F1
    - Claim verification accuracy
    - Evidence-grounded faithfulness
    - Abstention rate
    - Mean latency
    - Mean and standard deviation across seeds
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import string
import sys
import unicodedata

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any


LOGGER = logging.getLogger("dmcv_rag.evaluate")

DATASETS = (
    "fever",
    "hotpotqa",
    "musique",
    "qasper",
    "ragtruth",
)

BENCHMARK_VERSIONS = ("DMCV-v1", "DMCV-v2")


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def normalize_text(value: Any) -> str:
    """Normalize text for exact-match comparison."""
    if value is None:
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = " ".join(text.split())

    return text


def tokenize(value: Any) -> list[str]:
    """Tokenize normalized text for token-level F1."""
    normalized = normalize_text(value)
    return normalized.split() if normalized else []


def exact_match(prediction: Any, reference: Any) -> float:
    """Return normalized exact-match score."""
    return float(normalize_text(prediction) == normalize_text(reference))


def token_f1(prediction: Any, reference: Any) -> float:
    """Calculate token-level precision, recall, and F1."""
    predicted_tokens = tokenize(prediction)
    reference_tokens = tokenize(reference)

    if not predicted_tokens and not reference_tokens:
        return 1.0

    if not predicted_tokens or not reference_tokens:
        return 0.0

    predicted_counts: dict[str, int] = defaultdict(int)
    reference_counts: dict[str, int] = defaultdict(int)

    for token in predicted_tokens:
        predicted_counts[token] += 1

    for token in reference_tokens:
        reference_counts[token] += 1

    overlap = sum(
        min(count, reference_counts[token])
        for token, count in predicted_counts.items()
    )

    if overlap == 0:
        return 0.0

    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)

    return 2 * precision * recall / (precision + recall)


def extract_reference(record: dict[str, Any]) -> Any:
    """
    Extract benchmark reference supervision.

    Returns None when no unambiguous reference is available.
    """
    supervision = record.get("supervision") or {}

    if not isinstance(supervision, dict):
        return None

    if supervision.get("reference") is not None:
        return supervision["reference"]

    labels = supervision.get("labels") or {}

    if isinstance(labels, dict) and labels.get("label") is not None:
        return labels["label"]

    answers = supervision.get("answers")

    if answers is not None:
        return answers

    return None


def flatten_reference(value: Any) -> list[str]:
    """Convert supported answer representations to text alternatives."""
    if value is None:
        return []

    if isinstance(value, str):
        return [value]

    if isinstance(value, (int, float)):
        return [str(value)]

    if isinstance(value, list):
        alternatives = []

        for item in value:
            alternatives.extend(flatten_reference(item))

        return alternatives

    if isinstance(value, dict):
        for key in ("text", "answer", "value", "answers"):
            if key in value:
                return flatten_reference(value[key])

        return []

    return []


def best_answer_scores(
    prediction: Any,
    references: list[str],
) -> tuple[float | None, float | None]:
    """Calculate the best score over available reference answers."""
    if not references:
        return None, None

    em_scores = [
        exact_match(prediction, reference)
        for reference in references
    ]

    f1_scores = [
        token_f1(prediction, reference)
        for reference in references
    ]

    return max(em_scores), max(f1_scores)


def is_abstention(prediction: dict[str, Any]) -> bool:
    """Determine abstention from explicit metadata or response text."""
    if "abstained" in prediction:
        return bool(prediction["abstained"])

    action = str(prediction.get("action", "")).strip().lower()

    if action == "abstain":
        return True

    status = str(prediction.get("status", "")).strip().lower()

    if status in {"abstained", "abstain"}:
        return True

    return False


def get_context_text(record: dict[str, Any]) -> str:
    """Collect source context from the prepared record."""
    inference = record.get("inference") or {}
    context_units = inference.get("context_units") or []

    if not isinstance(context_units, list):
        return ""

    texts = []

    for unit in context_units:
        if isinstance(unit, dict):
            text = unit.get("text")

            if text:
                texts.append(str(text))

    return " ".join(texts)


def get_prediction_evidence(prediction: dict[str, Any]) -> str:
    """Extract retrieved evidence or supporting context from prediction."""
    for key in (
        "retrieved_context",
        "evidence",
        "context",
        "supporting_evidence",
    ):
        value = prediction.get(key)

        if isinstance(value, str):
            return value

        if isinstance(value, list):
            parts = []

            for item in value:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))

            return " ".join(parts)

    return ""


def calculate_faithfulness(
    prediction: dict[str, Any],
    source_record: dict[str, Any],
) -> float | None:
    """
    Read an explicitly supplied faithfulness score, or calculate a
    transparent lexical evidence-support proxy.

    The lexical proxy is NOT a semantic entailment metric. It must not
    be reported as equivalent to the paper's learned NLI verifier.
    """
    supplied_score = prediction.get("faithfulness_score")

    if supplied_score is not None:
        try:
            score = float(supplied_score)
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid faithfulness_score: {supplied_score}"
            )

        if not 0.0 <= score <= 1.0:
            raise ValueError(
                f"faithfulness_score must be between 0 and 1: {score}"
            )

        return score

    generated_text = str(prediction.get("prediction", "")).strip()

    if not generated_text:
        return None

    evidence = get_prediction_evidence(prediction)

    if not evidence:
        evidence = get_context_text(source_record)

    if not evidence:
        return None

    answer_tokens = set(tokenize(generated_text))
    evidence_tokens = set(tokenize(evidence))

    if not answer_tokens:
        return None

    return len(answer_tokens & evidence_tokens) / len(answer_tokens)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL records and validate their structure."""
    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(
                    f"Blank line in {path} at line {line_number}"
                )

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object in {path} at line {line_number}"
                )

            records.append(record)

    return records


def index_records(
    records: list[dict[str, Any]],
    source_name: str,
) -> dict[str, dict[str, Any]]:
    """Index records by their unique record_id."""
    indexed = {}

    for position, record in enumerate(records):
        record_id = record.get("record_id")

        if record_id is None:
            raise ValueError(
                f"{source_name}: record at position {position} "
                "has no record_id"
            )

        record_id = str(record_id)

        if record_id in indexed:
            raise ValueError(
                f"{source_name}: duplicate record_id {record_id}"
            )

        indexed[record_id] = record

    return indexed


def evaluate_record(
    prediction: dict[str, Any],
    reference_record: dict[str, Any],
) -> dict[str, Any]:
    """Calculate available metrics for one prediction."""
    dataset = str(
        prediction.get("dataset")
        or reference_record.get("dataset")
        or ""
    ).lower()

    task_type = str(reference_record.get("task_type", ""))

    output = str(prediction.get("prediction", ""))

    if prediction.get("prediction") is None:
        raise ValueError(
            f"Missing prediction text for record "
            f"{prediction.get('record_id')}"
        )

    if not isinstance(prediction.get("prediction"), str):
        raise ValueError(
            f"Prediction must be a string for record "
            f"{prediction.get('record_id')}"
        )

    reference = extract_reference(reference_record)
    references = flatten_reference(reference)

    em, f1 = best_answer_scores(output, references)

    abstained = is_abstention(prediction)

    faithfulness = calculate_faithfulness(
        prediction,
        reference_record,
    )

    result = {
        "record_id": str(prediction["record_id"]),
        "dataset": dataset,
        "task_type": task_type,
        "exact_match": em,
        "token_f1": f1,
        "faithfulness": faithfulness,
        "abstained": abstained,
        "latency_seconds": None,
        "verification_correct": None,
    }

    latency = prediction.get("latency_seconds")

    if latency is not None:
        latency = float(latency)

        if not math.isfinite(latency) or latency < 0:
            raise ValueError(
                f"Invalid latency for record {prediction['record_id']}"
            )

        result["latency_seconds"] = latency

    if dataset == "fever" and reference is not None:
        result["verification_correct"] = exact_match(
            output,
            reference,
        )

    return result


def safe_mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def summarize_records(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate evaluation metrics for a group of predictions."""
    metric_names = (
        "exact_match",
        "token_f1",
        "faithfulness",
        "latency_seconds",
        "verification_correct",
    )

    summary: dict[str, Any] = {
        "n": len(records),
        "abstention_rate": (
            sum(record["abstained"] for record in records)
            / len(records)
            if records
            else None
        ),
    }

    for metric in metric_names:
        values = [
            float(record[metric])
            for record in records
            if record[metric] is not None
        ]

        summary[metric] = safe_mean(values)
        summary[f"{metric}_n"] = len(values)

    return summary


def aggregate_by_seed(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Calculate per-seed summaries and across-seed mean and standard deviation."""
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for record in records:
        if record.get("seed") is None:
            continue

        grouped[int(record["seed"])].append(record)

    per_seed = {
        str(seed): summarize_records(seed_records)
        for seed, seed_records in sorted(grouped.items())
    }

    metrics = (
        "exact_match",
        "token_f1",
        "faithfulness",
        "abstention_rate",
        "latency_seconds",
        "verification_correct",
    )

    across_seed = {}

    for metric in metrics:
        values = [
            summary[metric]
            for summary in per_seed.values()
            if summary.get(metric) is not None
        ]

        across_seed[metric] = {
            "mean": safe_mean(values),
            "std": stdev(values) if len(values) > 1 else None,
            "seed_count": len(values),
        }

    return {
        "per_seed": per_seed,
        "across_seed": across_seed,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")

    temporary_path.replace(path)


def write_csv(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "record_id",
        "dataset",
        "benchmark_version",
        "seed",
        "task_type",
        "exact_match",
        "token_f1",
        "faithfulness",
        "abstained",
        "latency_seconds",
        "verification_correct",
    ]

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for record in records:
            writer.writerow(record)

    temporary_path.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate DMCV-RAG saved predictions."
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="JSONL file containing model predictions.",
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/evaluation"),
    )

    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        default=None,
    )

    parser.add_argument(
        "--benchmark-version",
        choices=BENCHMARK_VERSIONS,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed associated with this prediction file.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    predictions_path = args.predictions.resolve()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()

    LOGGER.info("Loading predictions: %s", predictions_path)

    try:
        predictions = load_jsonl(predictions_path)

        if not predictions:
            raise ValueError("Prediction file contains no records")

        prediction_ids = [
            str(record.get("record_id"))
            for record in predictions
        ]

        if any(record.get("record_id") is None for record in predictions):
            raise ValueError("Every prediction must contain record_id")

        if len(set(prediction_ids)) != len(prediction_ids):
            raise ValueError(
                "Prediction file contains duplicate record_id values"
            )

        inferred_datasets = {
            str(record.get("dataset", "")).lower()
            for record in predictions
            if record.get("dataset")
        }

        if args.dataset:
            inferred_datasets.add(args.dataset)

        if len(inferred_datasets) != 1:
            raise ValueError(
                "Predictions must identify exactly one dataset. "
                "Use --dataset when the dataset field is absent."
            )

        dataset = next(iter(inferred_datasets))

        if dataset not in DATASETS:
            raise ValueError(f"Unsupported dataset: {dataset}")

        reference_path = data_dir / dataset / "test.jsonl"

        LOGGER.info("Loading references: %s", reference_path)

        reference_records = index_records(
            load_jsonl(reference_path),
            str(reference_path),
        )

        evaluated = []

        for prediction in predictions:
            record_id = str(prediction["record_id"])

            if record_id not in reference_records:
                raise ValueError(
                    f"Prediction record_id {record_id} "
                    "does not exist in the test split"
                )

            reference_record = reference_records[record_id]

            result = evaluate_record(
                prediction,
                reference_record,
            )

            result["benchmark_version"] = (
                prediction.get("benchmark_version")
                or args.benchmark_version
                or "unspecified"
            )

            result["seed"] = (
                prediction.get("seed")
                if prediction.get("seed") is not None
                else args.seed
            )

            evaluated.append(result)

        summary = summarize_records(evaluated)
        seed_summary = aggregate_by_seed(evaluated)

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for record in evaluated:
            grouped[record["benchmark_version"]].append(record)

        version_summaries = {
            version: {
                "overall": summarize_records(version_records),
                "seed_aggregation": aggregate_by_seed(version_records),
            }
            for version, version_records in sorted(grouped.items())
        }

        report = {
            "project": "DMCV-RAG",
            "evaluation_type": "saved_prediction_evaluation",
            "dataset": dataset,
            "benchmark_version": args.benchmark_version or "from_predictions",
            "prediction_file": str(predictions_path),
            "reference_file": str(reference_path),
            "evaluated_at": __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ).isoformat(),
            "overall": summary,
            "seed_aggregation": seed_summary,
            "benchmark_versions": version_summaries,
            "metric_definitions": {
                "exact_match": (
                    "Normalized exact string match against available "
                    "reference answers."
                ),
                "token_f1": (
                    "Token-overlap F1 against available reference answers."
                ),
                "faithfulness": (
                    "Supplied faithfulness_score when present; otherwise "
                    "a lexical evidence-overlap proxy. The proxy is not "
                    "an NLI entailment score."
                ),
                "abstention_rate": (
                    "Fraction of predictions explicitly marked as abstentions."
                ),
                "latency_seconds": (
                    "Mean supplied per-query latency; not inferred."
                ),
                "verification_correct": (
                    "Exact classification match for FEVER records."
                ),
            },
            "limitations": [
                (
                    "Metrics are calculated only where reference supervision "
                    "is available."
                ),
                (
                    "Faithfulness lexical overlap is not equivalent to "
                    "DeBERTa-v3-large-MNLI verification."
                ),
                (
                    "Five-seed statistics require predictions from multiple "
                    "seeds. A single seed is not presented as a five-seed result."
                ),
                (
                    "This evaluator does not reproduce manuscript results "
                    "unless the corresponding predictions are supplied."
                ),
            ],
        }

        json_path = output_dir / f"{dataset}_evaluation.json"
        csv_path = output_dir / f"{dataset}_predictions_evaluated.csv"

        write_json(json_path, report)
        write_csv(csv_path, evaluated)

        print("\n" + "=" * 72)
        print("DMCV-RAG EVALUATION")
        print("=" * 72)
        print(f"Dataset:          {dataset}")
        print(f"Evaluated records: {summary['n']:,}")
        print(f"Exact Match:      {summary['exact_match']}")
        print(f"Token F1:         {summary['token_f1']}")
        print(f"Faithfulness:     {summary['faithfulness']}")
        print(f"Abstention rate:  {summary['abstention_rate']}")
        print(f"Mean latency:     {summary['latency_seconds']}")
        print(f"Verification acc: {summary['verification_correct']}")
        print(f"\nJSON report: {json_path}")
        print(f"CSV report:  {csv_path}")

        if seed_summary["per_seed"]:
            print("\nAcross-seed statistics:")
            for metric, values in seed_summary["across_seed"].items():
                print(
                    f"  {metric}: mean={values['mean']}, "
                    f"std={values['std']}, "
                    f"seeds={values['seed_count']}"
                )

        return 0

    except (OSError, ValueError, TypeError, KeyError) as exc:
        LOGGER.error("Evaluation failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
