"""
Action selection for the DMCV-RAG Dynamic Coordination Controller.

Maps multi-agent risk assessments to:
    ACCEPT
    RETRIEVE
    VERIFY
    REGENERATE
    ABSTAIN

Action selection is separate from risk estimation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


VALID_ACTIONS = {
    "ACCEPT",
    "RETRIEVE",
    "VERIFY",
    "REGENERATE",
    "ABSTAIN",
}


@dataclass
class ActionDecision:
    """Structured controller action decision."""

    action: str
    reason: str
    risk_score: float
    risk_level: str
    requires_retrieval: bool
    requires_verification: bool
    requires_regeneration: bool
    terminal: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ActionSelector:
    """
    Select the next controller action from risk and evidence signals.

    Parameters
    ----------
    low_risk_threshold:
        Boundary below which a sufficiently verified response can
        be accepted.
    high_risk_threshold:
        Boundary at which a response is considered high risk.
    max_retrieval_attempts:
        Maximum retrieval attempts before moving to another action.
    max_regeneration_attempts:
        Maximum regeneration attempts before abstaining.
    """

    def __init__(
        self,
        low_risk_threshold: float = 0.35,
        high_risk_threshold: float = 0.75,
        max_retrieval_attempts: int = 2,
        max_regeneration_attempts: int = 2,
    ) -> None:
        if not 0.0 < low_risk_threshold < 1.0:
            raise ValueError("Invalid low_risk_threshold")

        if not 0.0 < high_risk_threshold < 1.0:
            raise ValueError("Invalid high_risk_threshold")

        if low_risk_threshold >= high_risk_threshold:
            raise ValueError(
                "low_risk_threshold must be lower than "
                "high_risk_threshold"
            )

        if max_retrieval_attempts < 0:
            raise ValueError(
                "max_retrieval_attempts cannot be negative"
            )

        if max_regeneration_attempts < 0:
            raise ValueError(
                "max_regeneration_attempts cannot be negative"
            )

        self.low_risk_threshold = low_risk_threshold
        self.high_risk_threshold = high_risk_threshold
        self.max_retrieval_attempts = max_retrieval_attempts
        self.max_regeneration_attempts = max_regeneration_attempts

    @staticmethod
    def _number(value: Any, default: float = 0.0) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return default

        if not 0.0 <= result <= 1.0:
            return default

        return result

    @staticmethod
    def _count(value: Any) -> int:
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _decision(
        action: str,
        reason: str,
        risk_score: float,
        risk_level: str,
    ) -> ActionDecision:
        if action not in VALID_ACTIONS:
            raise ValueError(f"Unsupported action: {action}")

        return ActionDecision(
            action=action,
            reason=reason,
            risk_score=risk_score,
            risk_level=risk_level,
            requires_retrieval=action == "RETRIEVE",
            requires_verification=action == "VERIFY",
            requires_regeneration=action == "REGENERATE",
            terminal=action in {"ACCEPT", "ABSTAIN"},
        )

    def select_action(
        self,
        risk_assessment: dict[str, Any],
        verification: dict[str, Any] | None = None,
        challenge: dict[str, Any] | None = None,
        retrieval_attempts: int = 0,
        regeneration_attempts: int = 0,
        verification_completed: bool = False,
        retrieval_available: bool = True,
        generation_available: bool = True,
    ) -> ActionDecision:
        """
        Select the next action.

        Priority:
            1. Abstain when evidence is unavailable and no recovery
               path remains.
            2. Retrieve when evidence coverage is insufficient.
            3. Verify when verification has not yet been completed.
            4. Regenerate when high risk remains and regeneration
               is available.
            5. Accept only when risk is low and evidence is adequate.
            6. Otherwise abstain when recovery options are exhausted.
        """
        if not isinstance(risk_assessment, dict):
            raise TypeError("risk_assessment must be a dictionary")

        retrieval_attempts = self._count(retrieval_attempts)
        regeneration_attempts = self._count(regeneration_attempts)

        risk_score = self._number(
            risk_assessment.get("risk_score")
        )

        if risk_score < self.low_risk_threshold:
            risk_level = "LOW"
        elif risk_score < self.high_risk_threshold:
            risk_level = "MODERATE"
        else:
            risk_level = "HIGH"

        evidence_coverage = self._number(
            risk_assessment.get("evidence_coverage")
        )

        contradiction_rate = self._number(
            risk_assessment.get("contradiction_rate")
        )

        unsupported_rate = self._number(
            risk_assessment.get("unsupported_rate")
        )

        summary = {}
        if verification:
            summary = verification.get("summary", {})
            if not isinstance(summary, dict):
                summary = {}

        # Preserve an explicit model abstention as a terminal decision.
        if verification and verification.get("response_abstained") is True:
            return self._decision(
                "ABSTAIN",
                "The response explicitly abstains because sufficient evidence is unavailable.",
                risk_score,
                "HIGH",
            )

        total_claims = self._count(
            summary.get("total_claims")
        )

        unsupported_claims = self._count(
            summary.get("unsupported_claims")
        )

        challenge_counts = {}
        if challenge:
            challenge_counts = challenge.get(
                "severity_counts", {}
            )
            if not isinstance(challenge_counts, dict):
                challenge_counts = {}

        high_challenges = self._count(
            challenge_counts.get("HIGH")
        )
        unresolved_challenges = self._count(
            challenge_counts.get("UNRESOLVED")
        )

        # No evidence or incomplete coverage requires retrieval.
        insufficient_evidence = (
            total_claims == 0
            or evidence_coverage < 1.0
            or unsupported_claims > 0
        )

        if insufficient_evidence:
            if (
                retrieval_available
                and retrieval_attempts < self.max_retrieval_attempts
            ):
                return self._decision(
                    "RETRIEVE",
                    "Evidence coverage is incomplete or claims lack evidence.",
                    risk_score,
                    risk_level,
                )

            if (
                generation_available
                and regeneration_attempts < self.max_regeneration_attempts
                and total_claims > 0
            ):
                return self._decision(
                    "REGENERATE",
                    "Evidence recovery is exhausted; regenerate using available evidence.",
                    risk_score,
                    risk_level,
                )

            return self._decision(
                "ABSTAIN",
                "Insufficient evidence remains and recovery options are exhausted.",
                risk_score,
                risk_level,
            )

        # A completed verification pass is required before acceptance.
        if not verification_completed:
            return self._decision(
                "VERIFY",
                "Claim-level verification has not been completed for this iteration.",
                risk_score,
                risk_level,
            )

        # High-risk claims require another generation attempt when possible.
        if risk_score >= self.high_risk_threshold:
            if (
                generation_available
                and regeneration_attempts < self.max_regeneration_attempts
            ):
                return self._decision(
                    "REGENERATE",
                    "High residual risk requires response refinement.",
                    risk_score,
                    risk_level,
                )

            return self._decision(
                "ABSTAIN",
                "High residual risk remains after available refinement attempts.",
                risk_score,
                risk_level,
            )

        # Explicit contradiction signals require further investigation.
        if contradiction_rate > 0.0 or high_challenges > 0:
            if (
                retrieval_available
                and retrieval_attempts < self.max_retrieval_attempts
            ):
                return self._decision(
                    "RETRIEVE",
                    "Contradictory or high-severity challenge evidence requires further retrieval.",
                    risk_score,
                    risk_level,
                )

            if (
                generation_available
                and regeneration_attempts < self.max_regeneration_attempts
            ):
                return self._decision(
                    "REGENERATE",
                    "Conflicting evidence remains after retrieval attempts.",
                    risk_score,
                    risk_level,
                )

            return self._decision(
                "ABSTAIN",
                "Conflicting evidence remains unresolved.",
                risk_score,
                risk_level,
            )

        if unresolved_challenges > 0:
            return self._decision(
                "ABSTAIN",
                "Unresolved evidence challenges prevent reliable acceptance.",
                risk_score,
                risk_level,
            )

        # Accept only after verification and adequate evidence coverage.
        if (
            risk_score < self.low_risk_threshold
            and unsupported_rate == 0.0
            and evidence_coverage >= 1.0
        ):
            return self._decision(
                "ACCEPT",
                "All claims have evidence and residual risk is below the low-risk threshold.",
                risk_score,
                risk_level,
            )

        # Moderate risk requires another verification pass when possible.
        if not verification_completed:
            return self._decision(
                "VERIFY",
                "Moderate risk requires an additional verification pass.",
                risk_score,
                risk_level,
            )

        if (
            generation_available
            and regeneration_attempts < self.max_regeneration_attempts
        ):
            return self._decision(
                "REGENERATE",
                "Residual risk is above the acceptance threshold.",
                risk_score,
                risk_level,
            )

        return self._decision(
            "ABSTAIN",
            "Residual risk exceeds the acceptance threshold and refinement is unavailable.",
            risk_score,
            risk_level,
        )

    def select(
        self,
        risk_assessment: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return a serializable action decision."""
        return self.select_action(
            risk_assessment=risk_assessment,
            **kwargs,
        ).to_dict()


def select_action(
    risk_assessment: dict[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience function for controller action selection."""
    return ActionSelector().select(
        risk_assessment=risk_assessment,
        **kwargs,
    )
