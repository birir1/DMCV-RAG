"""
Challenge Agent for DMCV-RAG.

Adversarially examines claim-level evidence assessments.

Responsibilities:
    1. Inspect supporting, contradicting, and neutral evidence.
    2. Identify evidence conflicts and insufficient support.
    3. Detect weak or untraceable evidence.
    4. Incorporate optional counterfactual assessment results.
    5. Produce structured challenge signals for the controller.

The agent does not make final acceptance, regeneration, or
abstention decisions. Those decisions belong to the controller.
"""

from __future__ import annotations

from typing import Any, Sequence

from dmcv_rag.agents.evidence_agent import EvidenceAgent
from dmcv_rag.agents.counterfactual_agent import CounterfactualAgent


class ChallengeAgent:
    """
    Adversarial evidence assessment agent.

    Parameters
    ----------
    evidence_agent:
        Initialized EvidenceAgent.
    counterfactual_agent:
        Optional initialized CounterfactualAgent.
    support_threshold:
        Minimum NLI support probability used when identifying
        individually strong supporting evidence.
    contradiction_threshold:
        Minimum NLI contradiction probability used when identifying
        individually strong contradicting evidence.
    """

    def __init__(
        self,
        evidence_agent: EvidenceAgent,
        counterfactual_agent: CounterfactualAgent | None = None,
        support_threshold: float = 0.70,
        contradiction_threshold: float = 0.70,
    ) -> None:
        if evidence_agent is None:
            raise ValueError("evidence_agent must be provided")

        if not 0.0 <= support_threshold <= 1.0:
            raise ValueError("support_threshold must be between 0 and 1")

        if not 0.0 <= contradiction_threshold <= 1.0:
            raise ValueError(
                "contradiction_threshold must be between 0 and 1"
            )

        self.evidence_agent = evidence_agent
        self.counterfactual_agent = counterfactual_agent
        self.support_threshold = support_threshold
        self.contradiction_threshold = contradiction_threshold

    @staticmethod
    def _validate_text(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value.strip()

    @staticmethod
    def _safe_probability(
        probabilities: dict[str, Any],
        label: str,
    ) -> float:
        value = probabilities.get(label, 0.0)

        try:
            probability = float(value)
        except (TypeError, ValueError):
            return 0.0

        if not 0.0 <= probability <= 1.0:
            return 0.0

        return probability

    @staticmethod
    def _extract_evidence_text(item: dict[str, Any]) -> str:
        text = item.get("text")

        if isinstance(text, str):
            return text

        return ""

    def _inspect_evidence(
        self,
        evidence: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Classify evidence and identify weaknesses."""
        supporting = []
        contradicting = []
        neutral = []
        weak_or_unclassified = []
        missing_provenance = []

        for index, item in enumerate(evidence):
            if not isinstance(item, dict):
                weak_or_unclassified.append({
                    "index": index,
                    "reason": "INVALID_EVIDENCE_RECORD",
                })
                continue

            probabilities = item.get("probabilities", {})

            if not isinstance(probabilities, dict):
                probabilities = {}

            support = self._safe_probability(
                probabilities,
                "SUPPORTS",
            )
            contradiction = self._safe_probability(
                probabilities,
                "CONTRADICTS",
            )
            neutral_probability = self._safe_probability(
                probabilities,
                "NEUTRAL",
            )

            evidence_id = item.get(
                "evidence_id",
                f"evidence_{index + 1}",
            )

            record = {
                "evidence_id": str(evidence_id),
                "text": self._extract_evidence_text(item),
                "nli_label": item.get("nli_label"),
                "nli_confidence": item.get("nli_confidence"),
                "probabilities": {
                    "SUPPORTS": support,
                    "CONTRADICTS": contradiction,
                    "NEUTRAL": neutral_probability,
                },
                "rerank_score": item.get("rerank_score"),
            }

            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}

            has_provenance = any(
                metadata.get(field) is not None
                for field in (
                    "source",
                    "source_url",
                    "document_id",
                    "record_id",
                    "id",
                    "title",
                    "page_title",
                )
            )

            if not has_provenance:
                missing_provenance.append(str(evidence_id))

            if (
                support >= self.support_threshold
                and support > contradiction
            ):
                supporting.append(record)

            elif (
                contradiction >= self.contradiction_threshold
                and contradiction > support
            ):
                contradicting.append(record)

            elif (
                neutral_probability >= support
                and neutral_probability >= contradiction
            ):
                neutral.append(record)

            else:
                weak_or_unclassified.append({
                    **record,
                    "reason": "NO_CLEAR_NLI_RELATION",
                })

        return {
            "supporting": supporting,
            "contradicting": contradicting,
            "neutral": neutral,
            "weak_or_unclassified": weak_or_unclassified,
            "missing_provenance": missing_provenance,
        }

    def _counterfactual_assessment(
        self,
        claim: str,
        supplied_assessment: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Use supplied counterfactual results or invoke the agent."""
        if supplied_assessment is not None:
            if not isinstance(supplied_assessment, dict):
                raise TypeError(
                    "counterfactual_assessment must be a dictionary"
                )
            return supplied_assessment

        if self.counterfactual_agent is None:
            return None

        return self.counterfactual_agent.assess(claim)

    def challenge_claim(
        self,
        claim: str,
        claim_id: str | None = None,
        counterfactual_assessment: dict[str, Any] | None = None,
        evidence_assessment: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Challenge one claim using evidence and optional
        counterfactual assessment.
        """
        claim = self._validate_text(claim, "claim")

        # Reuse the Verification Agent's assessment when supplied.
        # This avoids repeating retrieval, reranking, and NLI inference.
        assessment = (
            evidence_assessment
            if evidence_assessment is not None
            else self.evidence_agent.assess_claim(claim)
        )

        if not isinstance(assessment, dict):
            raise TypeError(
                "EvidenceAgent.assess_claim() must return a dictionary"
            )

        evidence = assessment.get("evidence", [])

        if not isinstance(evidence, list):
            evidence = []

        inspection = self._inspect_evidence(evidence)

        supporting_count = len(inspection["supporting"])
        contradicting_count = len(inspection["contradicting"])
        neutral_count = len(inspection["neutral"])
        weak_count = len(inspection["weak_or_unclassified"])

        evidence_count = int(
            assessment.get("evidence_count", len(evidence))
        )

        flags = []

        if evidence_count == 0:
            flags.append("INSUFFICIENT_EVIDENCE")

        if contradicting_count > 0:
            flags.append("CONTRADICTING_EVIDENCE_FOUND")

        if supporting_count > 0 and contradicting_count > 0:
            flags.append("CONFLICTING_EVIDENCE")

        if supporting_count == 0 and evidence_count > 0:
            flags.append("NO_STRONG_SUPPORTING_EVIDENCE")

        if weak_count > 0:
            flags.append("WEAK_OR_UNCLASSIFIED_EVIDENCE")

        if neutral_count > 0:
            flags.append("NEUTRAL_EVIDENCE_FOUND")

        if inspection["missing_provenance"]:
            flags.append("EVIDENCE_PROVENANCE_INCOMPLETE")

        counterfactual = self._counterfactual_assessment(
            claim=claim,
            supplied_assessment=counterfactual_assessment,
        )

        counterfactual_comparison = None

        if counterfactual is not None:
            counterfactual_comparison = counterfactual.get(
                "comparison"
            )

            if counterfactual_comparison == (
                "COUNTERFACTUAL_EVIDENCE_STRONGER"
            ):
                flags.append("COUNTERFACTUAL_CHALLENGE")

            elif counterfactual_comparison == (
                "EVIDENCE_STRENGTH_COMPARABLE"
            ):
                flags.append("COUNTERFACTUAL_EVIDENCE_COMPARABLE")

            elif counterfactual_comparison == (
                "ORIGINAL_CLAIM_UNSUPPORTED_BY_RETRIEVED_EVIDENCE"
            ):
                flags.append("ORIGINAL_CLAIM_LACKS_RETRIEVED_SUPPORT")

        # Challenge severity is descriptive. It is not a final
        # controller action or a calibrated probability.
        if evidence_count == 0:
            severity = "UNRESOLVED"
        elif contradicting_count > supporting_count:
            severity = "HIGH"
        elif (
            supporting_count > 0
            and contradicting_count > 0
        ):
            severity = "HIGH"
        elif supporting_count == 0:
            severity = "MEDIUM"
        elif (
            counterfactual_comparison
            == "COUNTERFACTUAL_EVIDENCE_STRONGER"
        ):
            severity = "HIGH"
        elif weak_count > 0 or inspection["missing_provenance"]:
            severity = "MEDIUM"
        else:
            severity = "LOW"

        return {
            "agent": "challenge",
            "claim_id": claim_id or assessment.get("claim_id"),
            "claim": claim,
            "challenge_severity": severity,
            "challenge_flags": list(dict.fromkeys(flags)),
            "evidence_summary": {
                "total_evidence": evidence_count,
                "supporting_evidence": supporting_count,
                "contradicting_evidence": contradicting_count,
                "neutral_evidence": neutral_count,
                "weak_or_unclassified_evidence": weak_count,
                "missing_provenance_count": len(
                    inspection["missing_provenance"]
                ),
            },
            "evidence_inspection": inspection,
            "counterfactual_comparison": counterfactual_comparison,
            "counterfactual_assessment": counterfactual,
            "evidence_agent_status": assessment.get("status"),
        }

    def challenge_response(
        self,
        claims: Sequence[str],
        claim_ids: Sequence[str] | None = None,
        counterfactual_assessments: Sequence[
            dict[str, Any] | None
        ] | None = None,
        verification_assessments: Sequence[
            dict[str, Any] | None
        ] | None = None,
    ) -> dict[str, Any]:
        """Challenge a collection of claims from a generated response."""
        if not claims:
            return {
                "agent": "challenge",
                "challenge_status": "NO_CLAIMS",
                "total_claims": 0,
                "challenged_claims": 0,
                "severity_counts": {
                    "HIGH": 0,
                    "MEDIUM": 0,
                    "LOW": 0,
                    "UNRESOLVED": 0,
                },
                "claim_assessments": [],
            }

        if claim_ids is not None and len(claim_ids) != len(claims):
            raise ValueError(
                "claim_ids must have the same length as claims"
            )

        if (
            counterfactual_assessments is not None
            and len(counterfactual_assessments) != len(claims)
        ):
            raise ValueError(
                "counterfactual_assessments must have the same "
                "length as claims"
            )

        if (
            verification_assessments is not None
            and len(verification_assessments) != len(claims)
        ):
            raise ValueError(
                "verification_assessments must have the same "
                "length as claims"
            )

        results = []

        for index, claim in enumerate(claims):
            claim_id = (
                claim_ids[index]
                if claim_ids is not None
                else f"claim_{index + 1}"
            )

            counterfactual = (
                counterfactual_assessments[index]
                if counterfactual_assessments is not None
                else None
            )

            verification = (
                verification_assessments[index]
                if verification_assessments is not None
                else None
            )

            results.append(
                self.challenge_claim(
                    claim=claim,
                    claim_id=claim_id,
                    counterfactual_assessment=counterfactual,
                    evidence_assessment=verification,
                )
            )

        severity_counts = {
            severity: sum(
                result["challenge_severity"] == severity
                for result in results
            )
            for severity in ("HIGH", "MEDIUM", "LOW", "UNRESOLVED")
        }

        return {
            "agent": "challenge",
            "total_claims": len(results),
            "severity_counts": severity_counts,
            "challenged_claims": sum(
                result["challenge_severity"] in ("HIGH", "MEDIUM")
                for result in results
            ),
            "claim_assessments": results,
        }

    def run(
        self,
        claims: Sequence[str],
    ) -> dict[str, Any]:
        """Convenience entry point for multiple claims."""
        return self.challenge_response(claims)


def challenge_claim(
    claim: str,
    evidence_agent: EvidenceAgent,
    counterfactual_agent: CounterfactualAgent | None = None,
) -> dict[str, Any]:
    """Convenience function for challenging one claim."""
    agent = ChallengeAgent(
        evidence_agent=evidence_agent,
        counterfactual_agent=counterfactual_agent,
    )

    return agent.challenge_claim(claim)
