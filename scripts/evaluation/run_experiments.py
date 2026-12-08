#!/usr/bin/env python3
"""Run fresh DMCV-RAG evaluations using the actual retrieval and verification pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dmcv_rag.agents import (
    ChallengeAgent,
    CounterfactualAgent,
    EvidenceAgent,
    VerificationAgent,
)
from dmcv_rag.benchmarking.dataset_adapters import (
    SUPPORTED_DATASETS,
    load_dataset,
)
from dmcv_rag.controller import DynamicController
from dmcv_rag.evaluation.runner import EvaluationRunner
from dmcv_rag.generation import ResponseRefiner
from dmcv_rag.retrieval import CrossEncoderReranker, DenseRetriever
from dmcv_rag.verification import NLIVerifier

LOGGER = logging.getLogger("dmcv_rag.experiments")


def json_safe(value: Any, active: set[int] | None = None) -> Any:
    """Convert pipeline output into JSON-safe values and break circular references."""
    if active is None:
        active = set()

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, dict):
        object_id = id(value)
        if object_id in active:
            return "[Circular reference]"
        active.add(object_id)
        try:
            return {
                str(key): json_safe(item, active)
                for key, item in value.items()
            }
        finally:
            active.remove(object_id)

    if isinstance(value, (list, tuple, set)):
        object_id = id(value)
        if object_id in active:
            return "[Circular reference]"
        active.add(object_id)
        try:
            return [json_safe(item, active) for item in value]
        finally:
            active.remove(object_id)

    return str(value)


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested

    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def build_controller(
    dataset: str,
    args: argparse.Namespace,
    reranker: CrossEncoderReranker,
    verifier: NLIVerifier,
    generator: ResponseRefiner,
) -> DynamicController:
    index_dir = ROOT / "data" / "indexes" / dataset
    index_file = index_dir / "index.faiss"

    if not index_file.is_file():
        raise FileNotFoundError(
            f"FAISS index not found for {dataset}: {index_file}"
        )

    LOGGER.info("Loading %s FAISS index from %s", dataset, index_dir)

    retriever = DenseRetriever.load_index(
        directory=str(index_dir),
        device=args.device,
    )

    evidence_agent = EvidenceAgent(
        retriever=retriever,
        reranker=reranker,
        verifier=verifier,
        initial_retrieval_depth=args.initial_retrieval_depth,
        rerank_top_k=args.rerank_top_k,
    )

    counterfactual_agent = CounterfactualAgent(
        retriever=retriever,
        reranker=reranker,
        verifier=verifier,
        retrieval_depth=args.counterfactual_retrieval_depth,
        rerank_top_k=args.rerank_top_k,
    )

    verification_agent = VerificationAgent(
        evidence_agent=evidence_agent,
    )

    challenge_agent = ChallengeAgent(
        evidence_agent=evidence_agent,
        counterfactual_agent=counterfactual_agent,
    )

    return DynamicController(
        evidence_agent=evidence_agent,
        counterfactual_agent=counterfactual_agent,
        verification_agent=verification_agent,
        challenge_agent=challenge_agent,
        response_refiner=generator,
        max_iterations=args.max_iterations,
        max_retrieval_attempts=args.max_retrieval_attempts,
        max_regeneration_attempts=args.max_regeneration_attempts,
    )


def make_predictor(controller: DynamicController):
    def predict(example: dict[str, Any]) -> dict[str, Any]:
        query = example.get("question")

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                f"Example {example.get('record_id')} has no usable question."
            )

        result = controller.run_rag(
            query=query,
            response_id=str(example.get("record_id", example.get("id", ""))),
            initial_retrieval_depth=args_initial_depth,
        )

        # Keep the controller's original action and complete trace.
        # The evaluation layer uses "answer" and "action" for metric extraction.
        return {
            "answer": result.get("final_response", ""),
            "action": result.get("final_action", ""),
            "final_action": result.get("final_action", ""),
            "final_risk_assessment": json_safe(
                result.get("final_risk_assessment")
            ),
            "iterations_completed": result.get("iterations_completed"),
            "retrieval_attempts": result.get("retrieval_attempts"),
            "regeneration_attempts": result.get("regeneration_attempts"),
            "controller_output": json_safe(result),
        }

    return predict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fresh DMCV-RAG benchmark evaluations."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=SUPPORTED_DATASETS,
        default=["hotpotqa"],
        help="Datasets to evaluate. Default: hotpotqa.",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Examples per dataset. Use 0 for the full split. Default: 5.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-7B-Instruct",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--initial-retrieval-depth", type=int, default=5)
    parser.add_argument("--rerank-top-k", type=int, default=5)
    parser.add_argument("--counterfactual-retrieval-depth", type=int, default=5)
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--max-retrieval-attempts", type=int, default=2)
    parser.add_argument("--max-regeneration-attempts", type=int, default=2)
    parser.add_argument(
        "--run-id",
        default=datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ"),
    )
    parser.add_argument(
        "--output-root",
        default="experiments/runs",
    )
    parser.add_argument(
        "--data-root",
        default="data/processed",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset files and indexes without loading models.",
    )
    return parser.parse_args()


def main() -> None:
    global args_initial_depth

    args = parse_args()
    args.device = resolve_device(args.device)
    args_initial_depth = args.initial_retrieval_depth

    if args.limit < 0:
        raise ValueError("--limit must be zero or greater.")

    if args.initial_retrieval_depth not in (5, 8, 11, 15):
        raise ValueError("--initial-retrieval-depth must be 5, 8, 11, or 15.")

    set_seed(args.seed)

    run_dir = ROOT / args.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    manifest = {
        "run_id": args.run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "datasets": args.datasets,
        "split": args.split,
        "limit_per_dataset": args.limit or "all",
        "device": args.device,
        "model": args.model,
        "pipeline": "DMCV-RAG DynamicController.run_rag",
        "configuration": {
            "initial_retrieval_depth": args.initial_retrieval_depth,
            "rerank_top_k": args.rerank_top_k,
            "counterfactual_retrieval_depth": args.counterfactual_retrieval_depth,
            "max_iterations": args.max_iterations,
            "max_retrieval_attempts": args.max_retrieval_attempts,
            "max_regeneration_attempts": args.max_regeneration_attempts,
        },
        "dataset_runs": {},
    }

    # Validate all requested data and index paths before loading large models.
    for dataset in args.datasets:
        data_file = ROOT / args.data_root / dataset / f"{args.split}.jsonl"
        index_file = ROOT / "data" / "indexes" / dataset / "index.faiss"

        if not data_file.is_file():
            raise FileNotFoundError(f"Dataset split not found: {data_file}")
        if not index_file.is_file():
            raise FileNotFoundError(f"FAISS index not found: {index_file}")

        examples = load_dataset(
            dataset=dataset,
            split=args.split,
            root=ROOT / args.data_root,
            limit=args.limit or None,
        )

        manifest["dataset_runs"][dataset] = {
            "dataset_file": str(data_file.relative_to(ROOT)),
            "index_file": str(index_file.relative_to(ROOT)),
            "available_examples_loaded": len(examples),
            "status": "validated",
        }

        LOGGER.info(
            "%s: loaded %d examples; index file exists",
            dataset,
            len(examples),
        )

    if args.dry_run:
        manifest["status"] = "dry_run_validation_only"
        (run_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(manifest, indent=2))
        return

    LOGGER.info("Loading shared reranker, NLI verifier, and generator.")

    reranker = CrossEncoderReranker(device=args.device)
    verifier = NLIVerifier(device=args.device)

    generator = ResponseRefiner(
        model_name=args.model,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
    )
    generator.load(device_map="auto")

    overall_started = time.perf_counter()
    summary = {}

    for dataset in args.datasets:
        LOGGER.info("Starting fresh evaluation: %s", dataset)
        dataset_started = time.perf_counter()

        examples = load_dataset(
            dataset=dataset,
            split=args.split,
            root=ROOT / args.data_root,
            limit=args.limit or None,
        )

        controller = build_controller(
            dataset=dataset,
            args=args,
            reranker=reranker,
            verifier=verifier,
            generator=generator,
        )

        predictor = make_predictor(controller)

        dataset_output = run_dir / dataset
        evaluation = EvaluationRunner(
            predictor=predictor,
            experiment_name=f"dmcv_rag_{args.run_id}",
            output_dir=dataset_output,
        )

        result = evaluation.evaluate_examples(
            examples=examples,
            dataset_name=dataset,
            split=args.split,
            save=True,
        )

        metrics_path = dataset_output / "metrics.json"
        metrics_path.write_text(
            json.dumps(json_safe(result["metrics"]), indent=2),
            encoding="utf-8",
        )

        summary[dataset] = {
            "metrics": json_safe(result["metrics"]),
            "examples": len(result["predictions"]),
            "elapsed_seconds": round(
                time.perf_counter() - dataset_started,
                3,
            ),
            "status": "completed",
        }

        manifest["dataset_runs"][dataset].update({
            "status": "completed",
            "evaluated_examples": len(result["predictions"]),
            "metrics_file": str(metrics_path.relative_to(ROOT)),
        })

        LOGGER.info(
            "%s complete: %d examples, %d failures",
            dataset,
            result["metrics"]["total_examples"],
            result["metrics"]["failed_examples"],
        )

        # Release the dataset-specific controller and FAISS index.
        del controller

    manifest["status"] = "completed"
    manifest["elapsed_seconds"] = round(
        time.perf_counter() - overall_started,
        3,
    )

    (run_dir / "manifest.json").write_text(
        json.dumps(json_safe(manifest), indent=2),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(json_safe(summary), indent=2),
        encoding="utf-8",
    )

    print("\n========== FRESH EXPERIMENT SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print(f"\nRun directory: {run_dir}")


if __name__ == "__main__":
    main()
