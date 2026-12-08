"""
Natural Language Inference (NLI) verification for DMCV-RAG.

Uses a DeBERTa-v3-large MNLI model to classify evidence-claim pairs
as entailment, contradiction, or neutral.

The verifier supports individual claims, multiple evidence passages,
and batched claim-evidence verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-large"
DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 16

LABEL_ALIASES = {
    "entailment": "SUPPORTS",
    "contradiction": "CONTRADICTS",
    "neutral": "NEUTRAL",
}


@dataclass
class VerificationResult:
    """NLI classification result for a claim-evidence pair."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    claim: str
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "claim": self.claim,
            "evidence": self.evidence,
        }


class NLIVerifier:
    """
    DeBERTa MNLI-based evidence and claim verifier.

    Parameters
    ----------
    model_name:
        Hugging Face MNLI model identifier.
    device:
        Inference device. Defaults to CUDA when available.
    batch_size:
        Number of pairs processed per batch.
    max_length:
        Maximum tokenized input length.
    entailment_threshold:
        Minimum entailment probability for SUPPORTS.
    contradiction_threshold:
        Minimum contradiction probability for CONTRADICTS.
    trust_remote_code:
        Whether to trust custom model code.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        device: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
        entailment_threshold: float = 0.50,
        contradiction_threshold: float = 0.50,
        trust_remote_code: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        if max_length < 8:
            raise ValueError("max_length must be at least 8")

        for name, value in (
            ("entailment_threshold", entailment_threshold),
            ("contradiction_threshold", contradiction_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA requested but unavailable: {device}"
            )

        self.model_name = model_name
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )

        self.model.to(self.device)
        self.model.eval()

        self.label_mapping = self._resolve_label_mapping()

    def _resolve_label_mapping(self) -> dict[int, str]:
        """
        Resolve model output indices using the model configuration.

        Supports standard MNLI label names and common numeric mappings.
        """
        id2label = self.model.config.id2label
        mapping: dict[int, str] = {}

        for raw_id, raw_label in id2label.items():
            label = str(raw_label).strip().lower()
            label = label.replace("-", "_").replace(" ", "_")

            if label in ("entailment", "entails", "supports"):
                mapping[int(raw_id)] = "SUPPORTS"
            elif label in (
                "contradiction",
                "contradicts",
                "refutes",
            ):
                mapping[int(raw_id)] = "CONTRADICTS"
            elif label in ("neutral", "unknown"):
                mapping[int(raw_id)] = "NEUTRAL"

        if set(mapping.values()) != {
            "SUPPORTS",
            "CONTRADICTS",
            "NEUTRAL",
        }:
            raise ValueError(
                "Unable to resolve three MNLI classes from model "
                f"configuration: {id2label}"
            )

        return mapping

    @staticmethod
    def _validate_text(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value.strip()

    def predict(
        self,
        claim: str,
        evidence: str,
    ) -> VerificationResult:
        """
        Verify one claim against one evidence passage.

        Premise = evidence.
        Hypothesis = claim.
        """
        claim = self._validate_text(claim, "claim")
        evidence = self._validate_text(evidence, "evidence")

        results = self.predict_batch(
            claims=[claim],
            evidences=[evidence],
        )

        return results[0]

    def predict_batch(
        self,
        claims: Sequence[str],
        evidences: Sequence[str],
    ) -> list[VerificationResult]:
        """
        Verify aligned claim-evidence pairs.

        claims[i] is evaluated against evidences[i].
        """
        if len(claims) != len(evidences):
            raise ValueError(
                "claims and evidences must have equal lengths"
            )

        if not claims:
            return []

        claims = [
            self._validate_text(value, f"claims[{i}]")
            for i, value in enumerate(claims)
        ]

        evidences = [
            self._validate_text(value, f"evidences[{i}]")
            for i, value in enumerate(evidences)
        ]

        all_results: list[VerificationResult] = []

        for start in range(0, len(claims), self.batch_size):
            batch_claims = claims[start:start + self.batch_size]
            batch_evidences = evidences[start:start + self.batch_size]

            encoded = self.tokenizer(
                batch_evidences,
                batch_claims,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(self.device)
                for key, value in encoded.items()
            }

            with torch.inference_mode():
                logits = self.model(**encoded).logits
                probabilities = torch.softmax(
                    logits.float(),
                    dim=-1,
                ).cpu().numpy()

            for claim, evidence, row in zip(
                batch_claims,
                batch_evidences,
                probabilities,
            ):
                class_probabilities = {
                    self.label_mapping[index]: float(row[index])
                    for index in range(len(row))
                }

                entailment = class_probabilities["SUPPORTS"]
                contradiction = class_probabilities["CONTRADICTS"]

                # Explicit thresholds determine non-neutral decisions.
                if (
                    entailment >= self.entailment_threshold
                    and entailment >= contradiction
                ):
                    label = "SUPPORTS"
                elif (
                    contradiction >= self.contradiction_threshold
                    and contradiction > entailment
                ):
                    label = "CONTRADICTS"
                else:
                    label = "NEUTRAL"

                all_results.append(
                    VerificationResult(
                        label=label,
                        confidence=class_probabilities[label],
                        probabilities=class_probabilities,
                        claim=claim,
                        evidence=evidence,
                    )
                )

        return all_results

    def verify_claim(
        self,
        claim: str,
        evidence_passages: Sequence[str],
    ) -> dict[str, Any]:
        """
        Aggregate evidence-level verification for one claim.

        A claim is supported if at least one passage supports it and
        no passage has a stronger contradiction probability.

        A claim is contradicted if at least one passage contradicts it
        and no passage has a stronger entailment probability.

        Otherwise, the aggregate result is neutral.

        Individual passage results are retained for auditability.
        """
        claim = self._validate_text(claim, "claim")

        if not evidence_passages:
            return {
                "claim": claim,
                "label": "NEUTRAL",
                "confidence": 0.0,
                "probabilities": {
                    "SUPPORTS": 0.0,
                    "CONTRADICTS": 0.0,
                    "NEUTRAL": 1.0,
                },
                "evidence_results": [],
            }

        evidences = [
            self._validate_text(value, f"evidence_passages[{i}]")
            for i, value in enumerate(evidence_passages)
        ]

        results = self.predict_batch(
            claims=[claim] * len(evidences),
            evidences=evidences,
        )

        # Average complete NLI distributions across evidence passages.
        # Unlike independent class-wise maxima, this preserves a
        # normalized three-class probability distribution.
        aggregate_probabilities = {
            label: float(
                sum(
                    result.probabilities[label]
                    for result in results
                ) / len(results)
            )
            for label in ("SUPPORTS", "CONTRADICTS", "NEUTRAL")
        }

        # Normalize defensively against floating-point drift.
        probability_sum = sum(aggregate_probabilities.values())
        if probability_sum > 0.0:
            aggregate_probabilities = {
                label: value / probability_sum
                for label, value in aggregate_probabilities.items()
            }

        support_score = aggregate_probabilities["SUPPORTS"]
        contradiction_score = aggregate_probabilities["CONTRADICTS"]

        if (
            support_score >= self.entailment_threshold
            and support_score > contradiction_score
            and support_score >= aggregate_probabilities["NEUTRAL"]
        ):
            aggregate_label = "SUPPORTS"
        elif (
            contradiction_score >= self.contradiction_threshold
            and contradiction_score > support_score
            and contradiction_score >= aggregate_probabilities["NEUTRAL"]
        ):
            aggregate_label = "CONTRADICTS"
        else:
            aggregate_label = "NEUTRAL"

        return {
            "claim": claim,
            "label": aggregate_label,
            "confidence": aggregate_probabilities[aggregate_label],
            "probabilities": aggregate_probabilities,
            "evidence_results": [
                result.to_dict() for result in results
            ],
        }


def verify_claim(
    claim: str,
    evidence_passages: Sequence[str],
    model_name: str = DEFAULT_NLI_MODEL,
    device: str | None = None,
) -> dict[str, Any]:
    """Convenience function for one claim and its evidence passages."""
    verifier = NLIVerifier(
        model_name=model_name,
        device=device,
    )

    return verifier.verify_claim(
        claim=claim,
        evidence_passages=evidence_passages,
    )
