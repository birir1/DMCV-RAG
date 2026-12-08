"""
Claim extraction and natural language inference verification components.
"""

from dmcv_rag.verification.claim_extractor import (
    ClaimExtractor,
    ExtractedClaim,
    extract_claims,
)
from dmcv_rag.verification.nli_verifier import (
    NLIVerifier,
    VerificationResult,
    verify_claim,
)

__all__ = [
    "ClaimExtractor",
    "ExtractedClaim",
    "extract_claims",
    "NLIVerifier",
    "VerificationResult",
    "verify_claim",
]
