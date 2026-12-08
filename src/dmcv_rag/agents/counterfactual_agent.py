"""
Counterfactual Agent for DMCV-RAG.

Evaluates contrastive hypotheses against retrieved evidence.

Responsibilities:
    1. Construct or accept alternative hypotheses.
    2. Retrieve evidence relevant to each hypothesis.
    3. Rerank candidate passages.
    4. Evaluate evidence-hypothesis relationships using NLI.
    5. Compare original-claim and alternative-hypothesis evidence.

The agent does not make final acceptance or abstention decisions.
Those decisions belong to the Dynamic Coordination Controller.

Important:
    Automatically generated hypotheses use explicit logical negation.
    They are contrastive probes, not independently verified facts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

from dmcv_rag.retrieval.dense_retriever import DenseRetriever
from dmcv_rag.retrieval.reranker import CrossEncoderReranker
from dmcv_rag.verification.nli_verifier import NLIVerifier


DEFAULT_RETRIEVAL_DEPTH = 5


@dataclass
class CounterfactualEvidence:
    """Evidence assessment for one counterfactual hypothesis."""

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


class CounterfactualAgent:
    """
    Contrastive evidence assessment agent.

    Parameters
    ----------
    retriever:
        Initialized DenseRetriever.
    reranker:
        Initialized CrossEncoderReranker.
    verifier:
        Initialized NLIVerifier.
    retrieval_depth:
        Number of candidate passages retrieved per hypothesis.
    rerank_top_k:
        Number of passages retained for NLI assessment.
    """

    def __init__(
        self,
        retriever: DenseRetriever,
        reranker: CrossEncoderReranker,
        verifier: NLIVerifier,
        retrieval_depth: int = DEFAULT_RETRIEVAL_DEPTH,
        rerank_top_k: int | None = None,
    ) -> None:
        if retrieval_depth < 1:
            raise ValueError("retrieval_depth must be at least 1")

        if rerank_top_k is not None and rerank_top_k < 1:
            raise ValueError("rerank_top_k must be at least 1")

        self.retriever = retriever
        self.reranker = reranker
        self.verifier = verifier

        self.retrieval_depth = retrieval_depth
        self.rerank_top_k = (
            rerank_top_k
            if rerank_top_k is not None
            else retrieval_depth
        )

    @staticmethod
    def _validate_text(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value.strip()

    @staticmethod
    def construct_negated_hypothesis(claim: str) -> str:
        """
        Construct an explicit logical-negation probe.

        This is a contrastive hypothesis, not a natural-language
        paraphrase or an independently established alternative fact.
        """
        claim = CounterfactualAgent._validate_text(claim, "claim")

        normalized = claim.rstrip()

        if normalized.endswith("?"):
            raise ValueError(
                "Question-form input cannot be automatically negated. "
                "Provide an explicit alternative hypothesis."
            )

        return f"It is not the case that {normalized}"

    @staticmethod
    def _extract_text(document: dict[str, Any]) -> str:
        metadata = document.get("metadata", document)

        if not isinstance(metadata, dict):
            raise TypeError("Document metadata must be a dictionary")

        for field in ("text", "content", "passage"):
            value = metadata.get(field)

            if isinstance(value, str) and value.strip():
                return value.strip()

        raise ValueError(
            "Retrieved document has no usable textual content"
        )

    @staticmethod
    def _extract_id(
        document: dict[str, Any],
        fallback: str,
    ) -> str:
        metadata = document.get("metadata", document)

        if isinstance(metadata, dict):
            for field in ("id", "record_id", "document_id"):
                value = metadata.get(field)
                if value is not None:
                    return str(value)

        return fallback

    def _assess_hypothesis(
        self,
        hypothesis: str,
        hypothesis_id: str,
    ) -> dict[str, Any]:
        """Retrieve, rerank, and verify evidence for one hypothesis."""
        retrieved = self.retriever.search(
            query=hypothesis,
            top_k=self.retrieval_depth,
        )

        if not retrieved:
            return {
                "hypothesis_id": hypothesis_id,
                "hypothesis": hypothesis,
                "status": "NO_EVIDENCE",
                "evidence_count": 0,
                "probabilities": {
                    "SUPPORTS": 0.0,
                    "CONTRADICTS": 0.0,
                    "NEUTRAL": 1.0,
                },
                "evidence": [],
            }

        reranked = self.reranker.rerank_retrieval_results(
            query=hypothesis,
            retrieval_results=retrieved,
            top_k=self.rerank_top_k,
        )

        if not reranked:
            return {
                "hypothesis_id": hypothesis_id,
                "hypothesis": hypothesis,
                "status": "NO_EVIDENCE",
                "evidence_count": 0,
                "probabilities": {
                    "SUPPORTS": 0.0,
                    "CONTRADICTS": 0.0,
                    "NEUTRAL": 1.0,
                },
                "evidence": [],
            }

        evidence_texts = [
            self._extract_text(item["document"])
            for item in reranked
        ]

        nli_results = self.verifier.predict_batch(
            claims=[hypothesis] * len(evidence_texts),
            evidences=evidence_texts,
        )

        if len(nli_results) != len(reranked):
            raise RuntimeError(
                "NLI verifier returned an unexpected number of results"
            )

        assessments = []

        for index, (item, nli_result) in enumerate(
            zip(reranked, nli_results)
        ):
            original = item["document"]
            metadata = original.get("metadata", original)

            retrieval_score = original.get("score")

            assessment = CounterfactualEvidence(
                evidence_id=self._extract_id(
                    original,
                    fallback=f"{hypothesis_id}_evidence_{index + 1}",
                ),
                text=evidence_texts[index],
                retrieval_score=(
                    float(retrieval_score)
                    if retrieval_score is not None
                    else None
                ),
                rerank_score=float(item["score"]),
                nli_label=nli_result.label,
                nli_confidence=float(nli_result.confidence),
                probabilities={
                    key: float(value)
                    for key, value in nli_result.probabilities.items()
                },
                metadata=dict(metadata),
            )

            assessments.append(assessment)

        # Aggregate complete NLI distributions, not independent maxima.
        # Averaging preserves a valid probability distribution.
        count = float(len(assessments))
        support = sum(
            item.probabilities.get("SUPPORTS", 0.0)
            for item in assessments
        ) / count
        contradiction = sum(
            item.probabilities.get("CONTRADICTS", 0.0)
            for item in assessments
        ) / count
        neutral = sum(
            item.probabilities.get("NEUTRAL", 0.0)
            for item in assessments
        ) / count

        total = support + contradiction + neutral
        if total > 0:
            support /= total
            contradiction /= total
            neutral /= total

        if support > contradiction and support > neutral:
            status = "COUNTERFACTUAL_SUPPORTED"
        elif contradiction > support and contradiction > neutral:
            status = "COUNTERFACTUAL_CONTRADICTED"
        else:
            status = "COUNTERFACTUAL_UNRESOLVED"

        return {
            "hypothesis_id": hypothesis_id,
            "hypothesis": hypothesis,
            "status": status,
            "evidence_count": len(assessments),
            "probabilities": {
                "SUPPORTS": float(support),
                "CONTRADICTS": float(contradiction),
                "NEUTRAL": float(neutral),
            },
            "evidence": [
                item.to_dict()
                for item in assessments
            ],
        }

    def assess(
        self,
        claim: str,
        alternative_hypotheses: Sequence[str] | None = None,
        claim_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Assess counterfactual hypotheses for an original claim.

        If no explicit alternatives are supplied, one logical-negation
        probe is constructed.

        The original claim is also assessed so the controller can
        compare the competing evidence assessments.
        """
        claim = self._validate_text(claim, "claim")

        if alternative_hypotheses is None:
            alternatives = [
                self.construct_negated_hypothesis(claim)
            ]
            generation_method = "logical_negation"
        else:
            alternatives = [
                self._validate_text(value, f"alternative_hypotheses[{i}]")
                for i, value in enumerate(alternative_hypotheses)
            ]
            generation_method = "explicit_alternatives"

        if not alternatives:
            raise ValueError(
                "At least one alternative hypothesis is required"
            )

        # Remove duplicate alternatives while preserving order.
        alternatives = list(dict.fromkeys(alternatives))

        original_assessment = self._assess_hypothesis(
            hypothesis=claim,
            hypothesis_id="original",
        )

        counterfactual_assessments = []

        for index, hypothesis in enumerate(alternatives, start=1):
            counterfactual_assessments.append(
                self._assess_hypothesis(
                    hypothesis=hypothesis,
                    hypothesis_id=f"counterfactual_{index}",
                )
            )

        original_support = original_assessment[
            "probabilities"
        ]["SUPPORTS"]

        original_contradiction = original_assessment[
            "probabilities"
        ]["CONTRADICTS"]

        alternative_support_scores = [
            result["probabilities"]["SUPPORTS"]
            for result in counterfactual_assessments
            if result["evidence_count"] > 0
        ]

        strongest_alternative_support = (
            max(alternative_support_scores)
            if alternative_support_scores
            else 0.0
        )

        if original_assessment["evidence_count"] == 0:
            comparison = "ORIGINAL_CLAIM_UNSUPPORTED_BY_RETRIEVED_EVIDENCE"
        elif strongest_alternative_support > original_support:
            comparison = "COUNTERFACTUAL_EVIDENCE_STRONGER"
        elif original_support > strongest_alternative_support:
            comparison = "ORIGINAL_EVIDENCE_STRONGER"
        else:
            comparison = "EVIDENCE_STRENGTH_COMPARABLE"

        return {
            "agent": "counterfactual",
            "claim_id": claim_id,
            "original_claim": claim,
            "generation_method": generation_method,
            "original_assessment": original_assessment,
            "counterfactual_assessments": counterfactual_assessments,
            "comparison": comparison,
            "summary": {
                "original_support_probability": float(original_support),
                "original_contradiction_probability": float(
                    original_contradiction
                ),
                "strongest_counterfactual_support_probability": float(
                    strongest_alternative_support
                ),
            },
        }

    def run(
        self,
        claims: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Assess counterfactual hypotheses for multiple claims."""
        return [
            self.assess(
                claim=claim,
                claim_id=f"claim_{index + 1}",
            )
            for index, claim in enumerate(claims)
        ]


def assess_counterfactual(
    claim: str,
    retriever: DenseRetriever,
    reranker: CrossEncoderReranker,
    verifier: NLIVerifier,
    alternative_hypotheses: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convenience function for counterfactual evidence assessment."""
    agent = CounterfactualAgent(
        retriever=retriever,
        reranker=reranker,
        verifier=verifier,
    )

    return agent.assess(
        claim=claim,
        alternative_hypotheses=alternative_hypotheses,
    )
