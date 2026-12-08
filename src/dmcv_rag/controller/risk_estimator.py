"""
Risk estimation for DMCV-RAG.

Combines verification, counterfactual, and challenge-agent outputs
into a normalized risk assessment for the Dynamic Coordination
Controller.

Risk levels follow the manuscript's main decision regions:
    LOW:      risk < 0.35
    MODERATE: 0.35 <= risk < 0.75
    HIGH:     risk >= 0.75

The estimator reports diagnostic signals. It does not select
controller actions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class RiskAssessment:
    """Structured response-level risk assessment."""

    risk_score: float
    risk_level: str
    contradiction_rate: float
    unsupported_rate: float
    challenge_rate: float
    counterfactual_risk: float
    evidence_coverage: float
    supporting_claim_rate: float
    components: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RiskEstimator:
    """
    Estimate response risk from multi-agent assessments.

    Parameters
    ----------
    low_risk_threshold:
        Upper boundary for the low-risk region.
    high_risk_threshold:
        Boundary at which risk becomes high.
    """

    def __init__(
        self,
        low_risk_threshold: float = 0.35,
        high_risk_threshold: float = 0.75,
    ) -> None:
        if not 0.0 < low_risk_threshold < 1.0:
            raise ValueError(
                "low_risk_threshold must be between 0 and 1"
            )

        if not 0.0 < high_risk_threshold < 1.0:
            raise ValueError(
                "high_risk_threshold must be between 0 and 1"
            )

        if low_risk_threshold >= high_risk_threshold:
            raise ValueError(
                "low_risk_threshold must be lower than "
                "high_risk_threshold"
            )

        self.low_risk_threshold = low_risk_threshold
        self.high_risk_threshold = high_risk_threshold

    @staticmethod
    def _safe_rate(value: Any, default: float = 0.0) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return default

        if not 0.0 <= result <= 1.0:
            return default

        return result

    @staticmethod
    def _count(summary: dict[str, Any], key: str) -> int:
        try:
            return max(0, int(summary.get(key, 0)))
        except (TypeError, ValueError):
            return 0

    @classmethod
    def _verification_signals(
        cls,
        verification: dict[str, Any] | None,
    ) -> dict[str, float]:
        if not verification:
            return {
                "contradiction_rate": 0.0,
                "unsupported_rate": 0.0,
                "evidence_coverage": 0.0,
                "supporting_claim_rate": 0.0,
            }

        summary = verification.get("summary", {})
        if not isinstance(summary, dict):
            summary = {}

        total = cls._count(summary, "total_claims")

        if total == 0:
            assessments = verification.get(
                "claim_assessments", []
            )

            if isinstance(assessments, list):
                total = len(assessments)
            else:
                assessments = []

        else:
            assessments = verification.get(
                "claim_assessments", []
            )

        if total == 0:
            return {
                "contradiction_rate": 0.0,
                "unsupported_rate": 0.0,
                "evidence_coverage": 0.0,
                "supporting_claim_rate": 0.0,
            }

        contradicted = cls._count(
            summary, "contradicted_claims"
        )
        unsupported = cls._count(
            summary, "unsupported_claims"
        )
        supported = cls._count(
            summary, "supported_claims"
        )
        coverage = cls._safe_rate(
            summary.get("evidence_coverage"),
            default=-1.0,
        )

        # Fall back to individual claim assessments when summary
        # counts are absent.
        if assessments and (
            "total_claims" not in summary
        ):
            contradicted = sum(
                item.get("status") == "CONTRADICTED"
                for item in assessments
            )
            unsupported = sum(
                item.get("status") == "INSUFFICIENT_EVIDENCE"
                for item in assessments
            )
            supported = sum(
                item.get("status") == "SUPPORTED"
                for item in assessments
            )

        if coverage < 0.0:
            claims_with_evidence = cls._count(
                summary, "claims_with_evidence"
            )
            coverage = (
                claims_with_evidence / total
                if claims_with_evidence
                else max(
                    0.0,
                    1.0 - unsupported / total,
                )
            )

        return {
            "contradiction_rate": min(
                1.0, contradicted / total
            ),
            "unsupported_rate": min(
                1.0, unsupported / total
            ),
            "evidence_coverage": coverage,
            "supporting_claim_rate": min(
                1.0, supported / total
            ),
        }

    @classmethod
    def _challenge_signal(
        cls,
        challenge: dict[str, Any] | None,
    ) -> float:
        if not challenge:
            return 0.0

        counts = challenge.get("severity_counts", {})

        if isinstance(counts, dict):
            total = sum(
                cls._count(counts, key)
                for key in ("HIGH", "MEDIUM", "LOW", "UNRESOLVED")
            )

            if total:
                high = cls._count(counts, "HIGH")
                medium = cls._count(counts, "MEDIUM")
                unresolved = cls._count(counts, "UNRESOLVED")

                return min(
                    1.0,
                    (high + 0.5 * medium + unresolved) / total,
                )

        assessments = challenge.get("claim_assessments", [])

        if not isinstance(assessments, list) or not assessments:
            return 0.0

        severity_values = {
            "HIGH": 1.0,
            "MEDIUM": 0.5,
            "LOW": 0.0,
            "UNRESOLVED": 1.0,
        }

        return sum(
            severity_values.get(
                item.get("challenge_severity"), 0.0
            )
            for item in assessments
        ) / len(assessments)

    @classmethod
    def _counterfactual_signal(
        cls,
        counterfactual: dict[str, Any] | None,
    ) -> float:
        """Convert explicit counterfactual comparisons into a risk signal.

        NLI support probabilities for automatically negated claims are
        not treated as proof that the alternative hypothesis is true.
        """
        if not counterfactual:
            return 0.0

        comparison = counterfactual.get("comparison")

        risk_levels = {
            "COUNTERFACTUAL_EVIDENCE_STRONGER": 1.0,
            "ORIGINAL_CLAIM_UNSUPPORTED_BY_RETRIEVED_EVIDENCE": 1.0,
            "EVIDENCE_STRENGTH_COMPARABLE": 0.5,
            "ORIGINAL_EVIDENCE_STRONGER": 0.0,
            "NO_COUNTERFACTUAL_ASSESSMENTS": 0.0,
        }

        return risk_levels.get(comparison, 0.0)

    def estimate(
        self,
        verification: dict[str, Any] | None = None,
        challenge: dict[str, Any] | None = None,
        counterfactual: dict[str, Any] | None = None,
    ) -> RiskAssessment:
        """
        Estimate normalized response risk.

        The response risk is the maximum of the independent risk
        signals. This conservative aggregation prevents a strong
        score in one dimension from cancelling a serious warning
        in another dimension.
        """
        verification_signals = self._verification_signals(
            verification
        )

        contradiction_rate = verification_signals[
            "contradiction_rate"
        ]
        unsupported_rate = verification_signals[
            "unsupported_rate"
        ]
        evidence_coverage = verification_signals[
            "evidence_coverage"
        ]
        supporting_claim_rate = verification_signals[
            "supporting_claim_rate"
        ]

        challenge_rate = self._challenge_signal(challenge)

        counterfactual_risk = self._counterfactual_signal(
            counterfactual
        )

        components = {
            "contradiction_rate": contradiction_rate,
            "unsupported_rate": unsupported_rate,
            "challenge_rate": challenge_rate,
            "counterfactual_risk": counterfactual_risk,
        }

        risk_score = max(components.values())

        if risk_score < self.low_risk_threshold:
            risk_level = "LOW"
        elif risk_score < self.high_risk_threshold:
            risk_level = "MODERATE"
        else:
            risk_level = "HIGH"

        return RiskAssessment(
            risk_score=float(risk_score),
            risk_level=risk_level,
            contradiction_rate=float(contradiction_rate),
            unsupported_rate=float(unsupported_rate),
            challenge_rate=float(challenge_rate),
            counterfactual_risk=float(counterfactual_risk),
            evidence_coverage=float(evidence_coverage),
            supporting_claim_rate=float(supporting_claim_rate),
            components=components,
        )

    def estimate_from_agents(
        self,
        verification_result: dict[str, Any],
        challenge_result: dict[str, Any] | None = None,
        counterfactual_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Convenience method returning a serializable assessment."""
        return self.estimate(
            verification=verification_result,
            challenge=challenge_result,
            counterfactual=counterfactual_result,
        ).to_dict()


def estimate_risk(
    verification: dict[str, Any] | None = None,
    challenge: dict[str, Any] | None = None,
    counterfactual: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convenience function for response-level risk estimation."""
    return RiskEstimator().estimate_from_agents(
        verification_result=verification or {},
        challenge_result=challenge,
        counterfactual_result=counterfactual,
    )
