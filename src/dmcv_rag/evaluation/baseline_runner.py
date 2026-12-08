"""Baseline evaluation utilities for DMCV-RAG."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from dmcv_rag.benchmarking.dataset_adapters import load_dataset
from dmcv_rag.evaluation.runner import EvaluationRunner

LOGGER = logging.getLogger(__name__)


class BaselineRunner:
    """Run and compare baseline predictors on identical benchmark splits."""

    def __init__(
        self,
        baselines: Mapping[str, Callable[[Dict[str, Any]], Any]],
        output_dir: str | Path = "results/baselines",
    ) -> None:
        if not baselines:
            raise ValueError("At least one baseline predictor is required")

        for name, predictor in baselines.items():
            if not callable(predictor):
                raise TypeError(f"Baseline '{name}' must be callable")

        self.baselines = dict(baselines)
        self.output_dir = Path(output_dir)

    def evaluate(
        self,
        dataset_name: str,
        split: str = "test",
        data_root: str | Path = "data/processed",
        limit: Optional[int] = None,
        save: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate every baseline on the same loaded examples."""
        examples = load_dataset(
            dataset_name=dataset_name,
            split=split,
            data_root=Path(data_root),
        )

        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be greater than zero")
            examples = examples[:limit]

        baseline_results: Dict[str, Any] = {}

        for baseline_name, predictor in self.baselines.items():
            LOGGER.info(
                "Evaluating baseline '%s' on %s/%s (%d examples)",
                baseline_name,
                dataset_name,
                split,
                len(examples),
            )

            runner = EvaluationRunner(
                predictor=predictor,
                experiment_name=f"baseline_{baseline_name}",
                output_dir=self.output_dir,
            )

            result = runner.evaluate_examples(
                examples=examples,
                dataset_name=dataset_name,
                split=split,
                save=save,
            )

            baseline_results[baseline_name] = {
                "metrics": result["metrics"],
                "prediction_count": len(result["predictions"]),
                "predictions": result["predictions"],
            }

        comparison = {
            "dataset": dataset_name,
            "split": split,
            "example_count": len(examples),
            "baselines": {
                name: {
                    "metrics": result["metrics"],
                    "prediction_count": result["prediction_count"],
                }
                for name, result in baseline_results.items()
            },
        }

        output = {
            "comparison": comparison,
            "results": baseline_results,
        }

        if save:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            output_path = self.output_dir / (
                f"baseline_comparison_{dataset_name}_{split}.json"
            )
            with output_path.open("w", encoding="utf-8") as file:
                json.dump(
                    output,
                    file,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            output["output_path"] = str(output_path)

        return output


def make_fixed_retrieval_predictor(
    retriever: Any,
    generator: Any,
    top_k: int = 5,
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Build a fixed-depth retrieve-and-generate baseline.

    The retriever must expose retrieve(query, top_k=...).
    The generator must expose generate(prompt) or be callable.
    This baseline does not perform dynamic agent coordination.
    """
    if top_k < 1:
        raise ValueError("top_k must be greater than zero")

    def predictor(example: Dict[str, Any]) -> Dict[str, Any]:
        query = (
            example.get("question")
            or example.get("input")
            or example.get("query")
        )
        if not query:
            raise ValueError("Example does not contain a query or question")

        retrieved = retriever.retrieve(str(query), top_k=top_k)

        if isinstance(retrieved, Mapping):
            documents = retrieved.get(
                "documents",
                retrieved.get("results", retrieved.get("passages", [])),
            )
        else:
            documents = retrieved

        context_parts = []
        for item in documents or []:
            if isinstance(item, Mapping):
                text = (
                    item.get("text")
                    or item.get("content")
                    or item.get("passage")
                    or ""
                )
            else:
                text = str(item)

            if text:
                context_parts.append(str(text))

        context = "\n\n".join(context_parts)
        prompt = (
            "Answer the question using only the supplied evidence. "
            "If the evidence is insufficient, state that you cannot "
            "answer reliably.\n\n"
            f"Evidence:\n{context}\n\n"
            f"Question: {query}\n\nAnswer:"
        )

        if hasattr(generator, "generate"):
            generated = generator.generate(prompt)
        elif callable(generator):
            generated = generator(prompt)
        else:
            raise TypeError("generator must expose generate() or be callable")

        if isinstance(generated, Mapping):
            answer = (
                generated.get("text")
                or generated.get("answer")
                or generated.get("generated_text")
                or ""
            )
        else:
            answer = generated

        return {
            "answer": str(answer),
            "retrieved_documents": len(context_parts),
            "retrieval_depth": top_k,
            "baseline": "fixed_retrieval",
        }

    return predictor


def run_baseline_comparison(
    baselines: Mapping[str, Callable[[Dict[str, Any]], Any]],
    dataset_name: str,
    split: str = "test",
    data_root: str | Path = "data/processed",
    output_dir: str | Path = "results/baselines",
    limit: Optional[int] = None,
    save: bool = True,
) -> Dict[str, Any]:
    """Convenience entry point for baseline comparisons."""
    runner = BaselineRunner(
        baselines=baselines,
        output_dir=output_dir,
    )
    return runner.evaluate(
        dataset_name=dataset_name,
        split=split,
        data_root=data_root,
        limit=limit,
        save=save,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect baseline evaluation input records."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--root", default="data/processed")
    parser.add_argument("--limit", type=int, default=3)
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
                "available_examples": len(examples),
                "preview": examples[:args.limit],
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    _main()
