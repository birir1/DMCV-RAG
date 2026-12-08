"""Evaluation runner for DMCV-RAG benchmark experiments."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from dmcv_rag.benchmarking.dataset_adapters import load_dataset
from dmcv_rag.evaluation.metrics import (
    abstention_rate,
    classification_metrics,
    evaluate_qa,
    faithfulness_metrics,
    latency_metrics,
)

LOGGER = logging.getLogger(__name__)


def _first_present(record: Mapping[str, Any], keys: Sequence[str]) -> Any:
    """Return the first non-empty value for the supplied keys."""
    for key in keys:
        value = record.get(key)
        if value is not None:
            return value
    return None


def _as_mapping(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _extract_prediction(output: Any) -> Dict[str, Any]:
    """Normalize common pipeline output formats."""
    if isinstance(output, Mapping):
        result = dict(output)

        answer = _first_present(
            result,
            (
                "answer",
                "prediction",
                "response",
                "final_response",
                "generated_text",
                "output",
            ),
        )
        if answer is None:
            answer = ""

        result["prediction"] = str(answer)
        return result

    if output is None:
        return {"prediction": "", "abstained": False}

    return {"prediction": str(output)}


def _extract_reference(example: Mapping[str, Any]) -> Any:
    """Extract non-empty gold references without treating candidates as truth."""
    def usable(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, (list, tuple, dict)):
            return bool(value)
        return True

    for key in ("answers", "answer", "reference", "references"):
        value = example.get(key)
        if usable(value):
            return value

    supervision = _as_mapping(example.get("supervision"))
    for key in ("reference", "answers", "answer"):
        value = supervision.get(key)
        if usable(value):
            return value

    return None


def _extract_label(example: Mapping[str, Any]) -> Any:
    """Extract a classification target where one is available."""
    label = example.get("label")
    if label is not None:
        return label

    labels = _as_mapping(example.get("labels"))
    if labels.get("label") is not None:
        return labels["label"]

    supervision = _as_mapping(example.get("supervision"))
    labels = _as_mapping(supervision.get("labels"))
    return labels.get("label")


def _extract_faithfulness(output: Mapping[str, Any]) -> Optional[float]:
    """Read a faithfulness score produced by the verification pipeline."""
    value = _first_present(
        output,
        ("faithfulness", "faithfulness_score", "support_score"),
    )

    if value is None:
        verification = _as_mapping(output.get("verification"))
        value = _first_present(
            verification,
            ("faithfulness", "faithfulness_score", "support_score"),
        )

    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        LOGGER.warning("Ignoring non-numeric faithfulness score: %r", value)
        return None


def _extract_predicted_label(output: Mapping[str, Any]) -> Any:
    label = _first_present(
        output,
        ("predicted_label", "label", "verdict", "classification"),
    )

    if label is None:
        verification = _as_mapping(output.get("verification"))
        label = _first_present(
            verification,
            ("predicted_label", "label", "verdict", "classification"),
        )

    return label


def _is_abstention(output: Mapping[str, Any], prediction: str) -> bool:
    if output.get("abstained") is True:
        return True

    action = str(
        output.get("action", output.get("final_action", ""))
    ).strip().upper()
    if action == "ABSTAIN":
        return True

    return prediction.strip().upper() in {
        "ABSTAIN",
        "[ABSTAIN]",
        "INSUFFICIENT EVIDENCE",
    }


class EvaluationRunner:
    """Run a predictor over normalized benchmark examples.

    The predictor receives one normalized example dictionary and must
    return either a string or a mapping containing an answer/prediction.
    """

    def __init__(
        self,
        predictor: Callable[[Dict[str, Any]], Any],
        experiment_name: str = "dmcv_rag",
        output_dir: str | Path = "results",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if not callable(predictor):
            raise TypeError("predictor must be callable")

        self.predictor = predictor
        self.experiment_name = experiment_name
        self.output_dir = Path(output_dir)
        self.logger = logger or LOGGER

    def evaluate_examples(
        self,
        examples: Iterable[Mapping[str, Any]],
        dataset_name: str = "custom",
        split: str = "test",
        limit: Optional[int] = None,
        save: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate examples and optionally save detailed predictions."""
        records = list(examples)

        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be greater than zero")
            records = records[:limit]

        prediction_texts: List[str] = []
        references: List[Any] = []
        faithfulness_scores: List[Optional[float]] = []
        latencies: List[float] = []
        gold_labels: List[Any] = []
        predicted_labels: List[Any] = []
        abstention_flags: List[bool] = []
        detailed_results: List[Dict[str, Any]] = []

        for index, example in enumerate(records):
            example_dict = dict(example)
            record_id = example_dict.get(
                "record_id",
                example_dict.get("id", str(index)),
            )

            started = time.perf_counter()
            try:
                raw_output = self.predictor(example_dict)
                elapsed = time.perf_counter() - started
                output = _extract_prediction(raw_output)
                prediction = output["prediction"]
                error = None
            except Exception as exc:
                elapsed = time.perf_counter() - started
                output = {"prediction": "", "error": repr(exc)}
                prediction = ""
                error = repr(exc)
                self.logger.exception(
                    "Prediction failed for %s example %s",
                    dataset_name,
                    record_id,
                )

            reference = _extract_reference(example_dict)
            gold_label = _extract_label(example_dict)
            predicted_label = _extract_predicted_label(output)
            faithfulness = _extract_faithfulness(output)
            abstained = _is_abstention(output, prediction)

            prediction_texts.append(prediction)
            references.append(reference)
            faithfulness_scores.append(faithfulness)
            latencies.append(elapsed)
            abstention_flags.append(abstained)

            if gold_label is not None and predicted_label is not None:
                gold_labels.append(gold_label)
                predicted_labels.append(predicted_label)

            detailed_results.append(
                {
                    "record_id": record_id,
                    "dataset": dataset_name,
                    "split": split,
                    "prediction": prediction,
                    "reference": reference,
                    "gold_label": gold_label,
                    "predicted_label": predicted_label,
                    "faithfulness": faithfulness,
                    "latency_seconds": elapsed,
                    "abstained": abstained,
                    "error": error,
                    "pipeline_output": output,
                }
            )

        metrics: Dict[str, Any] = {
            "total_examples": len(records),
            "successful_examples": sum(
                result["error"] is None for result in detailed_results
            ),
            "failed_examples": sum(
                result["error"] is not None for result in detailed_results
            ),
            "abstention": abstention_rate(
                [
                    "ABSTAIN" if flag else prediction
                    for flag, prediction in zip(
                        abstention_flags,
                        prediction_texts,
                    )
                ]
            ),
            "latency": latency_metrics(latencies),
            "faithfulness": faithfulness_metrics(faithfulness_scores),
        }

        qa_metrics = evaluate_qa(prediction_texts, references)
        if qa_metrics["scored_examples"] > 0:
            metrics["qa"] = qa_metrics

        if gold_labels:
            metrics["classification"] = classification_metrics(
                predicted_labels,
                gold_labels,
            )

        result = {
            "experiment_name": self.experiment_name,
            "dataset": dataset_name,
            "split": split,
            "metrics": metrics,
            "predictions": detailed_results,
        }

        if save:
            self._save_result(result)

        return result

    def evaluate_dataset(
        self,
        dataset_name: str,
        split: str = "test",
        data_root: str | Path = "data/processed",
        limit: Optional[int] = None,
        save: bool = True,
    ) -> Dict[str, Any]:
        """Load a processed dataset split and evaluate it."""
        examples = load_dataset(
            dataset_name=dataset_name,
            split=split,
            data_root=Path(data_root),
        )

        return self.evaluate_examples(
            examples=examples,
            dataset_name=dataset_name,
            split=split,
            limit=limit,
            save=save,
        )

    def _save_result(self, result: Mapping[str, Any]) -> Path:
        """Write metrics and per-example outputs to a JSON file."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        dataset = str(result["dataset"])
        split = str(result["split"])
        filename = (
            f"{self.experiment_name}_{dataset}_{split}_"
            f"{time.strftime('%Y%m%d_%H%M%S')}.json"
        )
        output_path = self.output_dir / filename

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=2,
                default=str,
            )

        self.logger.info("Saved evaluation results to %s", output_path)
        return output_path


def run_evaluation(
    predictor: Callable[[Dict[str, Any]], Any],
    dataset_name: str,
    split: str = "test",
    data_root: str | Path = "data/processed",
    output_dir: str | Path = "results",
    experiment_name: str = "dmcv_rag",
    limit: Optional[int] = None,
    save: bool = True,
) -> Dict[str, Any]:
    """Convenience function for evaluating one dataset split."""
    runner = EvaluationRunner(
        predictor=predictor,
        experiment_name=experiment_name,
        output_dir=output_dir,
    )
    return runner.evaluate_dataset(
        dataset_name=dataset_name,
        split=split,
        data_root=data_root,
        limit=limit,
        save=save,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a processed DMCV-RAG benchmark split."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--root", default="data/processed")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    examples = load_dataset(
        dataset_name=args.dataset,
        split=args.split,
        data_root=Path(args.root),
    )

    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "split": args.split,
                "loaded_examples": len(examples),
                "preview": examples[: args.limit],
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    _main()
