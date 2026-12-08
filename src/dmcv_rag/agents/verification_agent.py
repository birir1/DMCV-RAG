"""
Verification Agent for DMCV-RAG.

Coordinates claim extraction and evidence-based verification.

Pipeline:
    Generated response
        -> Claim extraction
        -> Evidence Agent assessment per claim
        -> Claim-level verification
        -> Response-level verification summary

The Verification Agent does not make final generation or abstention
decisions. Those decisions belong to the Dynamic Coordination Controller.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Sequence

from dmcv_rag.agents.evidence_agent import EvidenceAgent
from dmcv_rag.verification.claim_extractor import (
    ClaimExtractor,
    extract_claims,
)


class VerificationAgent:
    """
    Claim-level and response-level evidence verification.

    Parameters
    ----------
    evidence_agent:
        Initialized EvidenceAgent responsible for retrieval,
        reranking, and NLI-based evidence assessment.
    claim_extractor:
        Optional initialized ClaimExtractor. If omitted, the
        extract_claims convenience function is used.
    """

    def __init__(
        self,
        evidence_agent: EvidenceAgent,
        claim_extractor: ClaimExtractor | None = None,
    ) -> None:
        if evidence_agent is None:
            raise ValueError("evidence_agent must be provided")

        self.evidence_agent = evidence_agent
        self.claim_extractor = claim_extractor

    @staticmethod
    def _validate_text(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value.strip()

    @staticmethod
    def _to_mapping(value: Any) -> dict[str, Any]:
        """Convert supported claim representations to dictionaries."""
        if isinstance(value, dict):
            return dict(value)

        if is_dataclass(value):
            return asdict(value)

        if isinstance(value, str):
            return {"text": value}

        if hasattr(value, "__dict__"):
            return dict(vars(value))

        raise TypeError(
            f"Unsupported extracted claim type: {type(value).__name__}"
        )

    @classmethod
    def _normalize_claim(
        cls,
        claim: Any,
        index: int,
    ) -> dict[str, Any]:
        item = cls._to_mapping(claim)

        text = (
            item.get("text")
            or item.get("claim")
            or item.get("content")
        )

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Extracted claim at position {index} has no text"
            )

        return {
            "claim_id": str(
                item.get("claim_id")
                or item.get("id")
                or f"claim_{index + 1}"
            ),
            "text": text.strip(),
            "start": item.get("start"),
            "end": item.get("end"),
            "source": item,
        }

    def extract(self, response: str) -> list[dict[str, Any]]:
        """Extract and normalize candidate claims from a response."""
        response = self._validate_text(response, "response")

        if self.claim_extractor is None:
            extracted = extract_claims(response)
        else:
            extractor = self.claim_extractor

            if hasattr(extractor, "extract"):
                extracted = extractor.extract(response)
            elif hasattr(extractor, "extract_claims"):
                extracted = extractor.extract_claims(response)
            else:
                raise TypeError(
                    "ClaimExtractor must provide extract() "
                    "or extract_claims()"
                )

        if extracted is None:
            return []

        if isinstance(extracted, (str, dict)):
            extracted = [extracted]

        normalized = [
            self._normalize_claim(item, index)
            for index, item in enumerate(extracted)
        ]

        # Preserve order while removing duplicate claim text.
        unique_claims = []
        seen = set()

        for item in normalized:
            key = item["text"].casefold()

            if key in seen:
                continue

            seen.add(key)
            unique_claims.append(item)

        return unique_claims

    def verify_claim(
        self,
        claim: str,
        claim_id: str | None = None,
    ) -> dict[str, Any]:
        """Verify one claim through the Evidence Agent."""
        claim = self._validate_text(claim, "claim")

        assessment = self.evidence_agent.assess_claim(claim)

        if not isinstance(assessment, dict):
            raise TypeError(
                "EvidenceAgent.assess_claim() must return a dictionary"
            )

        probabilities = assessment.get(
            "aggregate_probabilities",
            assessment.get("probabilities", {}),
        )

        if not isinstance(probabilities, dict):
            probabilities = {}

        support = float(probabilities.get("SUPPORTS", 0.0))
        contradiction = float(probabilities.get("CONTRADICTS", 0.0))
        neutral = float(probabilities.get("NEUTRAL", 0.0))

        evidence_count = int(assessment.get("evidence_count", 0))

        evidence_status = assessment.get("status", "")

        if evidence_count == 0:
            status = "INSUFFICIENT_EVIDENCE"
        elif evidence_status == "SUPPORTING_EVIDENCE":
            status = "SUPPORTED"
        elif evidence_status == "CONTRADICTING_EVIDENCE":
            status = "CONTRADICTED"
        else:
            # Neutral or mixed evidence cannot establish contradiction.
            status = "MIXED_OR_NEUTRAL"

        return {
            "claim_id": (
                claim_id
                or assessment.get("claim_id")
                or "claim_1"
            ),
            "claim": claim,
            "status": status,
            "evidence_count": evidence_count,
            "probabilities": {
                "SUPPORTS": support,
                "CONTRADICTS": contradiction,
                "NEUTRAL": neutral,
            },
            "evidence": assessment.get("evidence", []),
            "evidence_agent_status": assessment.get("status"),
        }

    @staticmethod
    def _summarize(
        claim_results: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Aggregate claim-level verification results."""
        total = len(claim_results)

        if total == 0:
            return {
                "status": "NO_CLAIMS_EXTRACTED",
                "total_claims": 0,
                "supported_claims": 0,
                "contradicted_claims": 0,
                "mixed_or_neutral_claims": 0,
                "unsupported_claims": 0,
                "claims_with_evidence": 0,
                "evidence_coverage": 0.0,
                "mean_probabilities": {
                    "SUPPORTS": 0.0,
                    "CONTRADICTS": 0.0,
                    "NEUTRAL": 0.0,
                },
            }

        supported = sum(
            result["status"] == "SUPPORTED"
            for result in claim_results
        )
        contradicted = sum(
            result["status"] == "CONTRADICTED"
            for result in claim_results
        )
        mixed = sum(
            result["status"] == "MIXED_OR_NEUTRAL"
            for result in claim_results
        )
        unsupported = sum(
            result["status"] == "INSUFFICIENT_EVIDENCE"
            for result in claim_results
        )

        claims_with_evidence = total - unsupported

        if claims_with_evidence == 0:
            overall_status = "INSUFFICIENT_EVIDENCE"
        elif supported == total:
            overall_status = "SUPPORTED"
        elif contradicted == total:
            overall_status = "CONTRADICTED"
        elif supported > 0 and contradicted > 0:
            overall_status = "MIXED_SUPPORT_AND_CONTRADICTION"
        elif contradicted > 0:
            overall_status = "CONTAINS_CONTRADICTED_CLAIMS"
        elif unsupported > 0:
            overall_status = "PARTIALLY_SUPPORTED"
        elif mixed > 0:
            overall_status = "MIXED_OR_NEUTRAL"
        else:
            overall_status = "UNRESOLVED"

        mean_probabilities = {}

        for label in ("SUPPORTS", "CONTRADICTS", "NEUTRAL"):
            mean_probabilities[label] = sum(
                result["probabilities"][label]
                for result in claim_results
            ) / total

        return {
            "status": overall_status,
            "total_claims": total,
            "supported_claims": supported,
            "contradicted_claims": contradicted,
            "mixed_or_neutral_claims": mixed,
            "unsupported_claims": unsupported,
            "claims_with_evidence": claims_with_evidence,
            "evidence_coverage": claims_with_evidence / total,
            "mean_probabilities": mean_probabilities,
        }

    def verify_response(
        self,
        response: str,
        response_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Extract and verify all candidate claims in a response.

        Returns individual claim results and an aggregate summary.
        """
        response = self._validate_text(response, "response")

        # An explicit abstention is not a factual claim to verify.
        normalized_response = " ".join(response.lower().split())
        abstention_phrases = (
            "the available evidence is insufficient",
            "evidence is insufficient to establish",
            "there is insufficient evidence",
            "i cannot determine from the available evidence",
            "i cannot answer based on the available evidence",
            "i do not have enough evidence",
            "unable to establish a reliable answer",
        )

        if any(
            phrase in normalized_response
            for phrase in abstention_phrases
        ):
            summary = {
                "status": "ABSTAINED",
                "total_claims": 0,
                "supported_claims": 0,
                "contradicted_claims": 0,
                "mixed_or_neutral_claims": 0,
                "unsupported_claims": 0,
                "claims_with_evidence": 0,
                "evidence_coverage": 0.0,
                "mean_probabilities": {
                    "SUPPORTS": 0.0,
                    "CONTRADICTS": 0.0,
                    "NEUTRAL": 1.0,
                },
            }
            return {
                "agent": "verification",
                "response_id": response_id,
                "response": response,
                "response_abstained": True,
                "verification_status": "ABSTAINED",
                "summary": summary,
                "claim_assessments": [],
            }

        claims = self.extract(response)

        claim_results = []

        for item in claims:
            result = self.verify_claim(
                claim=item["text"],
                claim_id=item["claim_id"],
            )

            result["source_span"] = {
                "start": item["start"],
                "end": item["end"],
            }

            claim_results.append(result)

        summary = self._summarize(claim_results)

        return {
            "agent": "verification",
            "response_id": response_id,
            "response": response,
            "response_abstained": False,
            "verification_status": summary["status"],
            "summary": summary,
            "claim_assessments": claim_results,
        }

    def run(
        self,
        responses: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Verify multiple generated responses."""
        results = []

        for index, response in enumerate(responses):
            results.append(
                self.verify_response(
                    response=response,
                    response_id=f"response_{index + 1}",
                )
            )

        return results


def verify_response(
    response: str,
    evidence_agent: EvidenceAgent,
) -> dict[str, Any]:
    """Convenience function for response-level verification."""
    agent = VerificationAgent(
        evidence_agent=evidence_agent,
    )

    return agent.verify_response(response)
