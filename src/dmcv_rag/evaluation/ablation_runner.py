"""Controlled ablation evaluation for DMCV-RAG."""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from dmcv_rag.benchmarking.dataset_adapters import load_dataset
from dmcv_rag.evaluation.runner import EvaluationRunner

LOGGER = logging.getLogger(__name__)


def _safe_name(value: str) -> str:
    """Convert an experiment name into a filesystem-safe identifier."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return name.strip("._-") or "ablation"


class AblationRunner:
    """Evaluate full and reduced DMCV-RAG configurations.

    Each variant is a predictor callable. Configuration metadata is stored
    alongside its results to make the experimental conditions explicit.
    """

    def __init__(
        self,
        variants: Mapping[str, Callable[[Dict[str, Any]], Any]],
        output_dir: str | Path = "results/ablations",
        configurations: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        if not variants:
            raise ValueError("At least one ablation variant is required")

        for name, predictor in variants.items():
            if not callable(predictor):
                raise TypeError(f"Variant '{name}' must be callable")

        self.variants = dict(variants)
        self.output_dir = Path(output_dir)
        self.configurations = {
            name: dict(config)
            for name, config in (configurations or {}).items()
        }

    def evaluate(
        self,
        dataset_name: str,
        split: str = "test",
        data_root: str | Path = "data/processed",
        limit: Optional[int] = None,
        save: bool = True,
    ) -> Dict[str, Any]:
        """Run all ablation variants on one benchmark split."""
        examples = load_dataset(
            dataset_name=dataset_name,
            split=split,
            data_root=Path(data_root),
        )

        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be greater than zero")
            examples = examples[:limit]

        variant_results: Dict[str, Any] = {}

        for variant_name, predictor in self.variants.items():
            LOGGER.info(
                "Evaluating ablation '%s' on %s/%s (%d examples)",
                variant_name,
                dataset_name,
                split,
                len(examples),
            )

            runner = EvaluationRunner(
                predictor=predictor,
                experiment_name=f"ablation_{_safe_name(variant_name)}",
                output_dir=self.output_dir,
            )

            result = runner.evaluate_examples(
                examples=examples,
                dataset_name=dataset_name,
                split=split,
                save=save,
            )

            variant_results[variant_name] = {
                "configuration": self.configurations.get(
                    variant_name, {}
                ),
                "metrics": result["metrics"],
                "predictions": result["predictions"],
            }

        comparison = {
            "experiment_type": "ablation",
            "dataset": dataset_name,
            "split": split,
            "example_count": len(examples),
            "variants": {
                name: {
                    "configuration": result["configuration"],
                    "metrics": result["metrics"],
                    "prediction_count": len(result["predictions"]),
                }
                for name, result in variant_results.items()
            },
        }

        output: Dict[str, Any] = {
            "comparison": comparison,
            "results": variant_results,
        }

        if save:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            filename = (
                f"ablation_{_safe_name(dataset_name)}_"
                f"{_safe_name(split)}_{time.strftime('%Y%m%d_%H%M%S')}.json"
            )
            output_path = self.output_dir / filename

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


def build_dmcv_ablation_variants(
    full_system: Callable[[Dict[str, Any]], Any],
    without_counterfactual: Callable[[Dict[str, Any]], Any],
    without_challenge: Callable[[Dict[str, Any]], Any],
    without_dynamic_coordination: Callable[[Dict[str, Any]], Any],
    without_verification: Callable[[Dict[str, Any]], Any],
) -> Dict[str, Callable[[Dict[str, Any]], Any]]:
    """Register the principal component-removal ablation conditions.

    The supplied predictors must implement the corresponding configurations.
    This function does not simulate component removal.
    """
    return {
        "full_dmcv_rag": full_system,
        "without_counterfactual_agent": without_counterfactual,
        "without_challenge_agent": without_challenge,
        "without_dynamic_coordination": without_dynamic_coordination,
        "without_verification": without_verification,
    }


def run_ablation_study(
    variants: Mapping[str, Callable[[Dict[str, Any]], Any]],
    dataset_name: str,
    split: str = "test",
    data_root: str | Path = "data/processed",
    output_dir: str | Path = "results/ablations",
    configurations: Optional[Mapping[str, Mapping[str, Any]]] = None,
    limit: Optional[int] = None,
    save: bool = True,
) -> Dict[str, Any]:
    """Convenience entry point for an ablation study."""
    runner = AblationRunner(
        variants=variants,
        output_dir=output_dir,
        configurations=configurations,
    )
    return runner.evaluate(
        dataset_name=dataset_name,
        split=split,
        data_root=data_root,
        limit=limit,
        save=save,
    )
