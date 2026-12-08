"""
Multi-agent components for DMCV-RAG.
"""

from dmcv_rag.agents.evidence_agent import EvidenceAgent
from dmcv_rag.agents.counterfactual_agent import CounterfactualAgent
from dmcv_rag.agents.verification_agent import VerificationAgent
from dmcv_rag.agents.challenge_agent import ChallengeAgent

__all__ = [
    "EvidenceAgent",
    "CounterfactualAgent",
    "VerificationAgent",
    "ChallengeAgent",
]