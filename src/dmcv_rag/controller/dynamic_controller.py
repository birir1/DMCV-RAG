"""
Dynamic Coordination Controller for DMCV-RAG.

Coordinates the four agents and controls the iterative verification
and refinement workflow.

Actions:
    ACCEPT
    RETRIEVE
    VERIFY
    REGENERATE
    ABSTAIN

The controller supports dependency injection so that individual
agents and components can be tested independently.
"""

from __future__ import annotations

from typing import Any

from dmcv_rag.agents.evidence_agent import EvidenceAgent
from dmcv_rag.agents.counterfactual_agent import CounterfactualAgent
from dmcv_rag.agents.verification_agent import VerificationAgent
from dmcv_rag.agents.challenge_agent import ChallengeAgent

from dmcv_rag.controller.risk_estimator import RiskEstimator
from dmcv_rag.controller.action_selector import ActionSelector
from dmcv_rag.generation.response_refiner import ResponseRefiner


class DynamicController:
    """
    Dynamic multi-agent coordination and refinement controller.

    Parameters
    ----------
    evidence_agent:
        Evidence retrieval and assessment agent.
    counterfactual_agent:
        Counterfactual evidence assessment agent.
    verification_agent:
        Claim-level verification agent.
    challenge_agent:
        Adversarial challenge agent.
    risk_estimator:
        Risk aggregation component.
    action_selector:
        Controller action selection component.
    response_refiner:
        Optional response refinement component.
    max_iterations:
        Maximum number of refinement iterations.
    max_retrieval_attempts:
        Maximum additional retrieval attempts.
    max_regeneration_attempts:
        Maximum regeneration attempts.
    """

    def __init__(
        self,
        evidence_agent: EvidenceAgent,
        counterfactual_agent: CounterfactualAgent,
        verification_agent: VerificationAgent,
        challenge_agent: ChallengeAgent,
        risk_estimator: RiskEstimator | None = None,
        action_selector: ActionSelector | None = None,
        response_refiner: Any | None = None,
        max_iterations: int = 3,
        max_retrieval_attempts: int = 2,
        max_regeneration_attempts: int = 2,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")

        if max_retrieval_attempts < 0:
            raise ValueError("max_retrieval_attempts cannot be negative")

        if max_regeneration_attempts < 0:
            raise ValueError(
                "max_regeneration_attempts cannot be negative"
            )

        required = {
            "evidence_agent": evidence_agent,
            "counterfactual_agent": counterfactual_agent,
            "verification_agent": verification_agent,
            "challenge_agent": challenge_agent,
        }

        missing = [
            name for name, component in required.items()
            if component is None
        ]

        if missing:
            raise ValueError(
                f"Missing required components: {', '.join(missing)}"
            )

        self.evidence_agent = evidence_agent
        self.counterfactual_agent = counterfactual_agent
        self.verification_agent = verification_agent
        self.challenge_agent = challenge_agent

        self.risk_estimator = risk_estimator or RiskEstimator()
        self.action_selector = action_selector or ActionSelector()

        # Use the Qwen-based refiner by default. Model loading is deferred
        # until the controller actually selects REGENERATE.
        self.response_refiner = (
            response_refiner
            if response_refiner is not None
            else ResponseRefiner()
        )

        self.max_iterations = max_iterations
        self.max_retrieval_attempts = max_retrieval_attempts
        self.max_regeneration_attempts = max_regeneration_attempts

    @staticmethod
    def _validate_text(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value.strip()

    def _extract_claims(
        self,
        verification_result: dict[str, Any],
    ) -> list[dict[str, Any]]:
        claims = verification_result.get("claim_assessments", [])

        if not isinstance(claims, list):
            raise TypeError(
                "Verification result claim_assessments must be a list"
            )

        return claims

    def _run_counterfactuals(
        self,
        claims: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        results = []

        for item in claims:
            result = self.counterfactual_agent.assess(
                claim=item["claim"],
                claim_id=item.get("claim_id"),
            )
            results.append(result)

        return results

    def _run_challenges(
        self,
        claims: list[dict[str, Any]],
        counterfactual_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Run challenges using assessments already produced by verification."""
        claim_texts = [
            item["claim"] for item in claims
        ]

        claim_ids = [
            item.get("claim_id", f"claim_{index + 1}")
            for index, item in enumerate(claims)
        ]

        verification_assessments = [
            item.get("verification_assessment")
            for item in claims
        ]

        return self.challenge_agent.challenge_response(
            claims=claim_texts,
            claim_ids=claim_ids,
            counterfactual_assessments=counterfactual_results,
            verification_assessments=verification_assessments,
        )

    def _aggregate_counterfactuals(
        self,
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Aggregate claim-level counterfactual comparisons without
        conflating missing original evidence with stronger alternatives.
        """
        comparisons = [
            item.get("comparison")
            for item in results
            if isinstance(item, dict)
        ]

        if not comparisons:
            comparison = "NO_COUNTERFACTUAL_ASSESSMENTS"
        elif "COUNTERFACTUAL_EVIDENCE_STRONGER" in comparisons:
            comparison = "COUNTERFACTUAL_EVIDENCE_STRONGER"
        elif (
            "ORIGINAL_CLAIM_UNSUPPORTED_BY_RETRIEVED_EVIDENCE"
            in comparisons
        ):
            comparison = (
                "ORIGINAL_CLAIM_UNSUPPORTED_BY_RETRIEVED_EVIDENCE"
            )
        elif "EVIDENCE_STRENGTH_COMPARABLE" in comparisons:
            comparison = "EVIDENCE_STRENGTH_COMPARABLE"
        elif "ORIGINAL_EVIDENCE_STRONGER" in comparisons:
            comparison = "ORIGINAL_EVIDENCE_STRONGER"
        else:
            comparison = "UNRESOLVED"

        return {
            "comparison": comparison,
            "claim_count": len(results),
            "comparison_counts": {
                label: comparisons.count(label)
                for label in (
                    "COUNTERFACTUAL_EVIDENCE_STRONGER",
                    "ORIGINAL_CLAIM_UNSUPPORTED_BY_RETRIEVED_EVIDENCE",
                    "EVIDENCE_STRENGTH_COMPARABLE",
                    "ORIGINAL_EVIDENCE_STRONGER",
                )
            },
            "claim_assessments": results,
        }

    def _run_agents(
        self,
        response: str,
        response_id: str | None,
    ) -> dict[str, Any]:
        """Run the four agents on the current response."""
        verification = self.verification_agent.verify_response(
            response=response,
            response_id=response_id,
        )

        claims = self._extract_claims(verification)

        # Preserve each Verification Agent assessment for reuse by
        # the Challenge Agent; avoid duplicate retrieval and NLI calls.
        verification_by_id = {
            item.get("claim_id"): item
            for item in verification.get("claim_assessments", [])
            if isinstance(item, dict)
        }

        for claim in claims:
            claim["verification_assessment"] = verification_by_id.get(
                claim.get("claim_id")
            )

        counterfactual_results = self._run_counterfactuals(claims)

        counterfactual = self._aggregate_counterfactuals(
            counterfactual_results
        )

        challenge = self._run_challenges(
            claims,
            counterfactual_results,
        )

        return {
            "verification": verification,
            "counterfactual": counterfactual,
            "challenge": challenge,
        }

    def _select_action(
        self,
        agent_results: dict[str, Any],
        risk: dict[str, Any],
        retrieval_attempts: int,
        regeneration_attempts: int,
        verification_completed: bool,
        retrieval_available: bool,
        generation_available: bool,
    ) -> dict[str, Any]:
        decision = self.action_selector.select(
            risk_assessment=risk,
            verification=agent_results["verification"],
            challenge=agent_results["challenge"],
            retrieval_attempts=retrieval_attempts,
            regeneration_attempts=regeneration_attempts,
            verification_completed=verification_completed,
            retrieval_available=retrieval_available,
            generation_available=generation_available,
        )

        return decision

    def _refine(
        self,
        response: str,
        user_query: str,
        risk: dict[str, Any],
        iteration: int,
        evidence: list[dict[str, Any]] | None = None,
    ) -> str:
        """Invoke the configured response refiner."""
        if self.response_refiner is None:
            raise RuntimeError(
                "REGENERATE was selected, but no response_refiner "
                "was configured."
            )

        refiner = self.response_refiner

        # Load Qwen lazily: normal ACCEPT/VERIFY workflows do not need
        # to allocate memory for the generation model.
        if isinstance(refiner, ResponseRefiner):
            if refiner.model is None or refiner.tokenizer is None:
                refiner.load()

        if hasattr(refiner, "refine"):
            refined = refiner.refine(
                response=response,
                query=user_query,
                risk_assessment=risk,
                iteration=iteration,
                evidence=evidence,
            )
        elif callable(refiner):
            refined = refiner(
                response=response,
                query=user_query,
                risk_assessment=risk,
                iteration=iteration,
                evidence=evidence,
            )
        else:
            raise TypeError(
                "response_refiner must be callable or expose refine()"
            )

        if isinstance(refined, dict):
            refined = (
                refined.get("response")
                or refined.get("text")
                or refined.get("generated_text")
            )

        if not isinstance(refined, str) or not refined.strip():
            raise RuntimeError(
                "Response refiner returned no usable response"
            )

        return refined.strip()

    def _retrieve_question_evidence(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve and rerank passages against the original question."""
        retrieved = self.evidence_agent.retrieve(
            claim=query,
            top_k=top_k,
        )
        if not retrieved:
            return []

        reranked = self.evidence_agent.rerank(
            claim=query,
            retrieved_documents=retrieved,
            top_k=top_k,
        )

        evidence = []
        for index, item in enumerate(reranked, start=1):
            document = item.get("document", {})
            metadata = document.get("metadata", document)

            evidence.append({
                "evidence_id": self.evidence_agent._extract_document_id(
                    document,
                    fallback=f"question_evidence_{index}",
                ),
                "text": self.evidence_agent._extract_document_text(document),
                "retrieval_score": document.get("score"),
                "rerank_score": float(item.get("score", 0.0)),
                "metadata": metadata if isinstance(metadata, dict) else {},
            })

        return evidence

    def run_rag(
        self,
        query: str,
        response_id: str | None = None,
        initial_retrieval_depth: int = 5,
    ) -> dict[str, Any]:
        """
        Execute question-level retrieval, initial Qwen generation,
        multi-agent verification, and dynamic evidence-aware refinement.
        """
        query = self._validate_text(query, "query")
        if initial_retrieval_depth not in (5, 8, 11, 15):
            raise ValueError(
                "initial_retrieval_depth must be one of 5, 8, 11, or 15."
            )

        if self.response_refiner is None:
            raise RuntimeError("No response generator is configured.")

        if isinstance(self.response_refiner, ResponseRefiner):
            if (
                self.response_refiner.model is None
                or self.response_refiner.tokenizer is None
            ):
                self.response_refiner.load()

        print(
            f"[DMCV-RAG] Retrieving {initial_retrieval_depth} "
            "passages for the original question..."
        )
        evidence = self._retrieve_question_evidence(
            query,
            top_k=initial_retrieval_depth,
        )

        print(f"[DMCV-RAG] Question-level evidence passages: {len(evidence)}")
        if not evidence:
            raise RuntimeError(
                "Question-level retrieval returned no usable evidence. "
                "Initial answer generation was stopped."
            )

        print("[DMCV-RAG] Generating initial evidence-grounded answer...")
        if hasattr(self.response_refiner, "generate"):
            initial_response = self.response_refiner.generate(
                query=query,
                evidence=evidence,
            )
        else:
            raise TypeError(
                "Configured response_refiner must implement generate()."
            )

        result = self.run(
            query=query,
            initial_response=initial_response,
            response_id=response_id,
            retrieval_available=True,
            generation_available=True,
            initial_evidence=evidence,
        )

        result["question_level_evidence"] = evidence
        result["initial_retrieval_depth"] = initial_retrieval_depth
        return result

    def run(
        self,
        query: str,
        initial_response: str,
        response_id: str | None = None,
        retrieval_available: bool = True,
        generation_available: bool | None = None,
        initial_evidence: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Execute the dynamic verification and refinement workflow.

        The caller supplies an initial generated response.
        The controller then coordinates the agents and selects actions.
        """
        query = self._validate_text(query, "query")
        response = self._validate_text(
            initial_response,
            "initial_response",
        )

        if generation_available is None:
            generation_available = self.response_refiner is not None

        retrieval_attempts = 0
        regeneration_attempts = 0
        current_evidence = list(initial_evidence or [])

        history = []
        final_action = "ABSTAIN"
        final_results = None
        final_risk = None
        final_decision = None

        for iteration in range(1, self.max_iterations + 1):
            agent_results = self._run_agents(
                response=response,
                response_id=response_id,
            )

            risk_assessment = self.risk_estimator.estimate_from_agents(
                verification_result=agent_results["verification"],
                challenge_result=agent_results["challenge"],
                counterfactual_result=agent_results["counterfactual"],
            )

            decision = self._select_action(
                agent_results=agent_results,
                risk=risk_assessment,
                retrieval_attempts=retrieval_attempts,
                regeneration_attempts=regeneration_attempts,
                verification_completed=True,
                retrieval_available=retrieval_available,
                generation_available=generation_available,
            )

            action = decision["action"]
            # Prefer another evidence retrieval over premature abstention.
            if (
                action == "ABSTAIN"
                and retrieval_available
                and retrieval_attempts < self.max_retrieval_attempts
                and iteration < self.max_iterations
            ):
                action = "RETRIEVE"
                decision["action"] = "RETRIEVE"
                decision["reason"] = (
                    "Additional evidence retrieval is available; "
                    "defer abstention until the retrieval budget is exhausted."
                )


            history.append({
                "iteration": iteration,
                "response": response,
                "risk_assessment": risk_assessment,
                "action_decision": decision,
                "verification": agent_results["verification"],
                "counterfactual": agent_results["counterfactual"],
                "challenge": agent_results["challenge"],
            })

            final_results = agent_results
            final_risk = risk_assessment
            final_action = action
            final_decision = decision

            if action in ("ACCEPT", "ABSTAIN"):
                break

            if action == "RETRIEVE":
                retrieval_attempts += 1

                # Expand retrieval depth according to the manuscript's
                # adaptive candidate-depth schedule: 5, 8, 11, 15.
                depths = (5, 8, 11, 15)
                depth = depths[min(retrieval_attempts, len(depths) - 1)]

                current_evidence = self._retrieve_question_evidence(
                    query,
                    top_k=depth,
                )

                if not current_evidence:
                    final_action = "ABSTAIN"
                    final_decision = {
                        **decision,
                        "action": "ABSTAIN",
                        "reason": (
                            "Adaptive question-level retrieval returned "
                            "no usable evidence."
                        ),
                        "terminal": True,
                    }
                    break

                # The newly retrieved evidence must affect the answer,
                # rather than merely repeating verification on old text.
                if generation_available:
                    if regeneration_attempts >= self.max_regeneration_attempts:
                        final_action = "ABSTAIN"
                        final_decision = {
                            **decision,
                            "action": "ABSTAIN",
                            "reason": (
                                "Regeneration limit reached after "
                                "additional evidence retrieval."
                            ),
                            "terminal": True,
                        }
                        break

                    regeneration_attempts += 1
                    response = self._refine(
                        response=response,
                        user_query=query,
                        risk=risk_assessment,
                        iteration=iteration,
                        evidence=current_evidence,
                    )

                if iteration == self.max_iterations:
                    final_action = "ABSTAIN"
                    final_decision = {
                        **decision,
                        "action": "ABSTAIN",
                        "reason": (
                            "Maximum controller iterations reached "
                            "after adaptive retrieval."
                        ),
                        "terminal": True,
                    }
                    break

                continue

            if action == "VERIFY":
                # The next loop performs a fresh verification pass.
                if iteration == self.max_iterations:
                    final_action = "ABSTAIN"
                    final_decision = {
                        **decision,
                        "action": "ABSTAIN",
                        "reason": (
                            "Maximum controller iterations reached "
                            "before a terminal decision."
                        ),
                        "terminal": True,
                    }
                    break

                continue

            if action == "REGENERATE":
                regeneration_attempts += 1

                if regeneration_attempts > self.max_regeneration_attempts:
                    final_action = "ABSTAIN"
                    final_decision = {
                        **decision,
                        "action": "ABSTAIN",
                        "reason": "Regeneration attempt limit exceeded.",
                        "terminal": True,
                    }
                    break

                if not generation_available:
                    final_action = "ABSTAIN"
                    final_decision = {
                        **decision,
                        "action": "ABSTAIN",
                        "reason": "Generation is unavailable.",
                        "terminal": True,
                    }
                    break

                response = self._refine(
                    response=response,
                    user_query=query,
                    risk=risk_assessment,
                    iteration=iteration,
                    evidence=current_evidence,
                )

                if iteration == self.max_iterations:
                    final_action = "ABSTAIN"
                    final_decision = {
                        **decision,
                        "action": "ABSTAIN",
                        "reason": (
                            "Maximum controller iterations reached "
                            "after regeneration."
                        ),
                        "terminal": True,
                    }
                    break

        if final_results is None:
            raise RuntimeError("Controller completed without agent results")

        return {
            "controller": "dynamic_coordination_controller",
            "response_id": response_id,
            "query": query,
            "initial_response": initial_response,
            "final_response": response,
            "final_question_level_evidence": current_evidence,
            "final_action": final_action,
            "final_decision": final_decision,
            "final_risk_assessment": final_risk,
            "final_verification": final_results["verification"],
            "final_counterfactual": final_results["counterfactual"],
            "final_challenge": final_results["challenge"],
            "iterations_completed": len(history),
            "retrieval_attempts": retrieval_attempts,
            "regeneration_attempts": regeneration_attempts,
            "history": history,
        }


def run_controller(
    query: str,
    initial_response: str,
    evidence_agent: EvidenceAgent,
    counterfactual_agent: CounterfactualAgent,
    verification_agent: VerificationAgent,
    challenge_agent: ChallengeAgent,
    response_refiner: Any | None = None,
) -> dict[str, Any]:
    """Convenience entry point for the DMCV-RAG controller."""
    controller = DynamicController(
        evidence_agent=evidence_agent,
        counterfactual_agent=counterfactual_agent,
        verification_agent=verification_agent,
        challenge_agent=challenge_agent,
        response_refiner=response_refiner,
    )

    return controller.run(
        query=query,
        initial_response=initial_response,
    )
