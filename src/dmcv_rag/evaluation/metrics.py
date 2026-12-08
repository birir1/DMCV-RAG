"""Evaluation metrics for DMCV-RAG.

Implements answer-level QA metrics, classification metrics, faithfulness
aggregation, abstention statistics, and latency summaries.

Missing references and missing annotations are treated as unavailable,
not as negative examples.
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


_ARTICLES = {"a", "an", "the"}


def normalize_answer(text: Any) -> str:
    """Normalize an answer using standard SQuAD-style text normalization."""
    if text is None:
        return ""

    text = str(text).lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _tokenize(text: Any) -> List[str]:
    normalized = normalize_answer(text)
    return normalized.split() if normalized else []


def exact_match_score(prediction: Any, reference: Any) -> float:
    """Return normalized exact match for one prediction/reference pair."""
    return float(normalize_answer(prediction) == normalize_answer(reference))


def token_f1_score(prediction: Any, reference: Any) -> float:
    """Return token-overlap F1 for one prediction/reference pair."""
    prediction_tokens = _tokenize(prediction)
    reference_tokens = _tokenize(reference)

    if not prediction_tokens and not reference_tokens:
        return 1.0
    if not prediction_tokens or not reference_tokens:
        return 0.0

    common = Counter(prediction_tokens) & Counter(reference_tokens)
    overlap = sum(common.values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)

    return 2.0 * precision * recall / (precision + recall)


def _reference_list(reference: Any) -> List[str]:
    """Convert supported reference formats into a list of answer strings."""
    if reference is None:
        return []

    if isinstance(reference, str):
        return [reference] if reference.strip() else []

    if isinstance(reference, Mapping):
        for key in ("text", "answer", "free_form_answer", "reference"):
            value = reference.get(key)
            if isinstance(value, str) and value.strip():
                return [value]
        return []

    if isinstance(reference, Sequence) and not isinstance(reference, (str, bytes)):
        answers: List[str] = []
        for item in reference:
            answers.extend(_reference_list(item))
        return answers

    return []


def score_qa_example(
    prediction: Any,
    references: Any,
) -> Optional[Dict[str, float]]:
    """Score one QA prediction against one or more references.

    Returns None when no valid reference answer is available.
    """
    reference_list = _reference_list(references)
    if not reference_list:
        return None

    return {
        "exact_match": max(
            exact_match_score(prediction, reference)
            for reference in reference_list
        ),
        "token_f1": max(
            token_f1_score(prediction, reference)
            for reference in reference_list
        ),
    }


def evaluate_qa(
    predictions: Sequence[Any],
    references: Sequence[Any],
) -> Dict[str, Any]:
    """Evaluate a sequence of predictions against corresponding references."""
    if len(predictions) != len(references):
        raise ValueError(
            "predictions and references must have the same length "
            f"({len(predictions)} != {len(references)})"
        )

    scores = [
        score_qa_example(prediction, reference)
        for prediction, reference in zip(predictions, references)
    ]
    valid_scores = [score for score in scores if score is not None]

    if not valid_scores:
        return {
            "exact_match": None,
            "token_f1": None,
            "scored_examples": 0,
            "unscored_examples": len(predictions),
            "total_examples": len(predictions),
        }

    return {
        "exact_match": mean(score["exact_match"] for score in valid_scores),
        "token_f1": mean(score["token_f1"] for score in valid_scores),
        "scored_examples": len(valid_scores),
        "unscored_examples": len(predictions) - len(valid_scores),
        "total_examples": len(predictions),
    }


def classification_metrics(
    predictions: Sequence[Any],
    references: Sequence[Any],
    labels: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Calculate accuracy, macro precision, recall, and F1.

    Labels are inferred from the union of predictions and references when
    not supplied. Per-class scores are included for transparent reporting.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")

    pairs = [
        (str(prediction), str(reference))
        for prediction, reference in zip(predictions, references)
        if prediction is not None and reference is not None
    ]

    if not pairs:
        return {
            "accuracy": None,
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "scored_examples": 0,
            "unscored_examples": len(predictions),
            "per_class": {},
        }

    predicted = [pair[0] for pair in pairs]
    actual = [pair[1] for pair in pairs]

    class_labels = (
        sorted({str(label) for label in labels})
        if labels is not None
        else sorted(set(predicted) | set(actual))
    )

    if not class_labels:
        class_labels = sorted(set(predicted) | set(actual))

    per_class: Dict[str, Dict[str, float]] = {}

    for label in class_labels:
        true_positive = sum(
            p == label and y == label
            for p, y in zip(predicted, actual)
        )
        false_positive = sum(
            p == label and y != label
            for p, y in zip(predicted, actual)
        )
        false_negative = sum(
            p != label and y == label
            for p, y in zip(predicted, actual)
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(sum(value == label for value in actual)),
        }

    return {
        "accuracy": mean(
            float(prediction == reference)
            for prediction, reference in zip(predicted, actual)
        ),
        "macro_precision": mean(
            values["precision"] for values in per_class.values()
        ),
        "macro_recall": mean(
            values["recall"] for values in per_class.values()
        ),
        "macro_f1": mean(
            values["f1"] for values in per_class.values()
        ),
        "scored_examples": len(pairs),
        "unscored_examples": len(predictions) - len(pairs),
        "per_class": per_class,
    }


def faithfulness_metrics(
    faithfulness_scores: Sequence[Optional[float]],
) -> Dict[str, Any]:
    """Aggregate externally computed faithfulness scores.

    Scores must come from the verification pipeline; this function does
    not infer faithfulness from text overlap.
    """
    valid_scores = []

    for score in faithfulness_scores:
        if score is None:
            continue

        value = float(score)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                f"Faithfulness scores must be finite values in [0, 1]: {score}"
            )
        valid_scores.append(value)

    return {
        "faithfulness": mean(valid_scores) if valid_scores else None,
        "scored_examples": len(valid_scores),
        "unscored_examples": len(faithfulness_scores) - len(valid_scores),
    }


def abstention_rate(
    predictions: Sequence[Any],
    abstention_values: Sequence[str] = ("ABSTAIN",),
) -> Dict[str, Any]:
    """Calculate the proportion of predictions that explicitly abstain."""
    normalized_abstentions = {
        str(value).strip().upper() for value in abstention_values
    }

    abstained = sum(
        str(prediction).strip().upper() in normalized_abstentions
        for prediction in predictions
        if prediction is not None
    )
    observed = sum(prediction is not None for prediction in predictions)

    return {
        "abstention_rate": abstained / observed if observed else None,
        "abstained_examples": abstained,
        "observed_examples": observed,
        "unobserved_examples": len(predictions) - observed,
    }


def latency_metrics(
    latencies: Sequence[Optional[float]],
) -> Dict[str, Any]:
    """Summarize per-example latency values in seconds."""
    values = []

    for latency in latencies:
        if latency is None:
            continue

        value = float(latency)
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"Latency values must be finite and non-negative: {latency}"
            )
        values.append(value)

    if not values:
        return {
            "mean_seconds": None,
            "median_seconds": None,
            "p95_seconds": None,
            "min_seconds": None,
            "max_seconds": None,
            "measured_examples": 0,
            "unmeasured_examples": len(latencies),
        }

    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)

    return {
        "mean_seconds": mean(values),
        "median_seconds": median(values),
        "p95_seconds": ordered[p95_index],
        "min_seconds": min(values),
        "max_seconds": max(values),
        "measured_examples": len(values),
        "unmeasured_examples": len(latencies) - len(values),
    }


def evaluate_ragtruth_annotations(
    hallucination_annotations: Sequence[Optional[Sequence[Any]]],
) -> Dict[str, Any]:
    """Summarize available RAGTruth hallucination-span annotations.

    An example is counted as annotated only when its annotation value is
    present. Empty lists are valid annotations indicating no spans.
    """
    annotated = [
        annotations
        for annotations in hallucination_annotations
        if annotations is not None
    ]

    span_count = sum(len(annotations) for annotations in annotated)

    return {
        "annotated_examples": len(annotated),
        "unannotated_examples": (
            len(hallucination_annotations) - len(annotated)
        ),
        "hallucination_span_count": span_count,
        "examples_with_spans": sum(bool(annotations) for annotations in annotated),
        "span_rate_among_annotated": (
            sum(bool(annotations) for annotations in annotated) / len(annotated)
            if annotated
            else None
        ),
    }


def evaluate_run(
    predictions: Sequence[Any],
    references: Optional[Sequence[Any]] = None,
    faithfulness_scores: Optional[Sequence[Optional[float]]] = None,
    latencies: Optional[Sequence[Optional[float]]] = None,
    abstention_values: Sequence[str] = ("ABSTAIN",),
) -> Dict[str, Any]:
    """Compute the common DMCV-RAG evaluation summary."""
    results: Dict[str, Any] = {
        "total_examples": len(predictions),
        "abstention": abstention_rate(predictions, abstention_values),
    }

    if references is not None:
        results["qa"] = evaluate_qa(predictions, references)

    if faithfulness_scores is not None:
        if len(faithfulness_scores) != len(predictions):
            raise ValueError(
                "faithfulness_scores must align with predictions"
            )
        results["faithfulness"] = faithfulness_metrics(faithfulness_scores)

    if latencies is not None:
        if len(latencies) != len(predictions):
            raise ValueError("latencies must align with predictions")
        results["latency"] = latency_metrics(latencies)

    return results


# Compatibility aliases for callers using shorter metric names.
exact_match = exact_match_score
token_f1 = token_f1_score
compute_classification_metrics = classification_metrics
compute_faithfulness = faithfulness_metrics
compute_latency_metrics = latency_metrics
