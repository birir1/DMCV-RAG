"""
Evidence Agent for DMCV-RAG.

Responsibilities:
    1. Retrieve candidate evidence for a factual claim.
    2. Rerank candidates using a cross-encoder.
    3. Evaluate evidence-claim relationships using NLI.
    4. Return structured evidence assessments for the coordinator.

The agent does not independently generate answers or make final
acceptance/abstention decisions. Those decisions belong to the
Dynamic Coordination Controller.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

from dmcv_rag.retrieval.dense_retriever import DenseRetriever
from dmcv_rag.retrieval.reranker import CrossEncoderReranker
from dmcv_rag.verification.nli_verifier import NLIVerifier


DEFAULT_INITIAL_RETRIEVAL_DEPTH = 5


@dataclass
class EvidenceAssessment:
    """Structured assessment of one retrieved evidence passage."""

    evidence_id: str
    text: str
    retrieval_score: float | None
    rerank_score: float
    nli_label: str
    nli_confidence: float
    probabilities: dict[str, float]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceAgent:
    """
    Evidence retrieval and assessment agent.

    Parameters
    ----------
    retriever:
        Initialized DenseRetriever instance.
    reranker:
        Initialized CrossEncoderReranker instance.
    verifier:
        Initialized NLIVerifier instance.
    initial_retrieval_depth:
        Initial number of candidates retrieved. The manuscript uses
        an initial retrieval depth of five.
    rerank_top_k:
        Maximum number of reranked passages evaluated by NLI.
    """

    def __init__(
        self,
        retriever: DenseRetriever,
        reranker: CrossEncoderReranker,
        verifier: NLIVerifier,
        initial_retrieval_depth: int = DEFAULT_INITIAL_RETRIEVAL_DEPTH,
        rerank_top_k: int | None = None,
    ) -> None:
        if initial_retrieval_depth < 1:
            raise ValueError(
                "initial_retrieval_depth must be at least 1"
            )

        if rerank_top_k is not None and rerank_top_k < 1:
            raise ValueError("rerank_top_k must be at least 1")

        self.retriever = retriever
        self.reranker = reranker
        self.verifier = verifier

        self.initial_retrieval_depth = initial_retrieval_depth
        self.rerank_top_k = (
            rerank_top_k
            if rerank_top_k is not None
            else initial_retrieval_depth
        )

    @staticmethod
    def _validate_claim(claim: str) -> str:
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("claim must be a non-empty string")

        return claim.strip()

    @staticmethod
    def _extract_document_text(document: dict[str, Any]) -> str:
        """Extract passage text from a retrieval or reranking result."""
        metadata = document.get("metadata", document)

        if not isinstance(metadata, dict):
            raise TypeError("Evidence metadata must be a dictionary")

        for field in ("text", "content", "passage"):
            value = metadata.get(field)

            if isinstance(value, str) and value.strip():
                return value.strip()

        raise ValueError(
            "Retrieved evidence has no text, content, or passage field"
        )

    @staticmethod
    def _extract_document_id(
        document: dict[str, Any],
        fallback: str,
    ) -> str:
        """Extract a stable evidence identifier where available."""
        metadata = document.get("metadata", document)

        if isinstance(metadata, dict):
            for field in ("id", "record_id", "document_id"):
                value = metadata.get(field)

                if value is not None:
                    return str(value)

        return fallback

    def retrieve(
        self,
        claim: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve candidate evidence passages for a claim."""
        claim = self._validate_claim(claim)

        depth = (
            top_k
            if top_k is not None
            else self.initial_retrieval_depth
        )

        if depth < 1:
            raise ValueError("top_k must be at least 1")

        results = self.retriever.search(
            query=claim,
            top_k=depth,
        )

        return list(results)

    def rerank(
        self,
        claim: str,
        retrieved_documents: Sequence[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Rerank retrieved passages against the claim."""
        claim = self._validate_claim(claim)

        if not retrieved_documents:
            return []

        limit = top_k if top_k is not None else self.rerank_top_k

        if limit < 1:
            raise ValueError("top_k must be at least 1")

        return self.reranker.rerank_retrieval_results(
            query=claim,
            retrieval_results=retrieved_documents,
            top_k=limit,
        )

    def assess_claim(
        self,
        claim: str,
        top_k: int | None = None,
        claim_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Retrieve, rerank, and verify evidence for one claim.

        The returned probabilities are the NLI model outputs for each
        evidence passage. They are not calibrated probabilities of
        overall claim truth.
        """
        claim = self._validate_claim(claim)

        retrieved = self.retrieve(
            claim=claim,
            top_k=top_k,
        )

        if not retrieved:
            return {
                "agent": "evidence",
                "claim_id": claim_id,
                "claim": claim,
                "status": "NO_EVIDENCE",
                "evidence_count": 0,
                "aggregate_probabilities": {
                    "SUPPORTS": 0.0,
                    "CONTRADICTS": 0.0,
                    "NEUTRAL": 1.0,
                },
                "evidence": [],
            }

        reranked = self.rerank(
            claim=claim,
            retrieved_documents=retrieved,
        )

        if not reranked:
            return {
                "agent": "evidence",
                "claim_id": claim_id,
                "claim": claim,
                "status": "NO_EVIDENCE",
                "evidence_count": 0,
                "aggregate_probabilities": {
                    "SUPPORTS": 0.0,
                    "CONTRADICTS": 0.0,
                    "NEUTRAL": 1.0,
                },
                "evidence": [],
            }

        evidence_texts = [
            self._extract_document_text(item["document"])
            for item in reranked
        ]

        verification_results = self.verifier.predict_batch(
            claims=[claim] * len(evidence_texts),
            evidences=evidence_texts,
        )

        if len(verification_results) != len(reranked):
            raise RuntimeError(
                "NLI verifier returned an unexpected number of results"
            )

        assessments: list[EvidenceAssessment] = []

        for index, (ranked_item, verification) in enumerate(
            zip(reranked, verification_results)
        ):
            original_document = ranked_item["document"]
            metadata = original_document.get(
                "metadata",
                original_document,
            )

            evidence_id = self._extract_document_id(
                original_document,
                fallback=f"evidence_{index + 1}",
            )

            retrieval_score = original_document.get("score")

            assessments.append(
                EvidenceAssessment(
                    evidence_id=evidence_id,
                    text=evidence_texts[index],
                    retrieval_score=(
                        float(retrieval_score)
                        if retrieval_score is not None
                        else None
                    ),
                    rerank_score=float(ranked_item["score"]),
                    nli_label=verification.label,
                    nli_confidence=float(verification.confidence),
                    probabilities={
                        key: float(value)
                        for key, value in verification.probabilities.items()
                    },
                    metadata=dict(metadata),
                )
            )

        # Aggregate complete per-passage NLI distributions.
        aggregate_probabilities = {
            label: float(
                sum(item.probabilities[label] for item in assessments)
                / len(assessments)
            )
            for label in ("SUPPORTS", "CONTRADICTS", "NEUTRAL")
        }

        probability_sum = sum(aggregate_probabilities.values())
        if probability_sum > 0.0:
            aggregate_probabilities = {
                label: value / probability_sum
                for label, value in aggregate_probabilities.items()
            }

        support_score = aggregate_probabilities["SUPPORTS"]
        contradiction_score = aggregate_probabilities["CONTRADICTS"]
        neutral_score = aggregate_probabilities["NEUTRAL"]

        entailment_threshold = getattr(
            self.verifier, "entailment_threshold", 0.5
        )
        contradiction_threshold = getattr(
            self.verifier, "contradiction_threshold", 0.5
        )

        # Evidence is descriptive; do not call it supporting or
        # contradicting unless the aggregate class is sufficiently strong.
        if (
            support_score >= entailment_threshold
            and support_score > contradiction_score
            and support_score >= neutral_score
        ):
            status = "SUPPORTING_EVIDENCE"
        elif (
            contradiction_score >= contradiction_threshold
            and contradiction_score > support_score
            and contradiction_score >= neutral_score
        ):
            status = "CONTRADICTING_EVIDENCE"
        else:
            status = "MIXED_OR_NEUTRAL_EVIDENCE"

        return {
            "agent": "evidence",
            "claim_id": claim_id,
            "claim": claim,
            "status": status,
            "evidence_count": len(assessments),
            "aggregate_probabilities": aggregate_probabilities,
            "evidence": [
                item.to_dict()
                for item in assessments
            ],
        }

    def run(
        self,
        claims: Sequence[str],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Assess multiple claims independently."""
        results = []

        for index, claim in enumerate(claims):
            results.append(
                self.assess_claim(
                    claim=claim,
                    top_k=top_k,
                    claim_id=f"claim_{index + 1}",
                )
            )

        return results


def assess_claim(
    claim: str,
    retriever: DenseRetriever,
    reranker: CrossEncoderReranker,
    verifier: NLIVerifier,
    top_k: int = DEFAULT_INITIAL_RETRIEVAL_DEPTH,
) -> dict[str, Any]:
    """Convenience interface for assessing one claim."""
    agent = EvidenceAgent(
        retriever=retriever,
        reranker=reranker,
        verifier=verifier,
        initial_retrieval_depth=top_k,
    )

    return agent.assess_claim(claim)
