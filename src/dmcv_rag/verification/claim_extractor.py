"""
Claim extraction for DMCV-RAG.

Extracts candidate factual claims from generated responses before
evidence assessment and NLI verification.

The extractor performs:
    1. Response normalization.
    2. Sentence segmentation.
    3. Removal of non-informative fragments.
    4. Duplicate removal.
    5. Stable claim identification.
    6. Preservation of source sentence positions.

This component does not determine whether a claim is true.
Truth assessment is performed separately by NLIVerifier.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence


DEFAULT_MIN_CLAIM_LENGTH = 12
DEFAULT_MAX_CLAIM_LENGTH = 2000


@dataclass(frozen=True)
class ExtractedClaim:
    """A candidate factual claim extracted from a response."""

    claim_id: str
    text: str
    sentence_index: int
    start_char: int
    end_char: int
    source_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ClaimExtractor:
    """
    Deterministic claim extraction from generated language-model output.

    Parameters
    ----------
    min_claim_length:
        Minimum number of characters required for a candidate claim.
    max_claim_length:
        Maximum number of characters allowed in one candidate claim.
    preserve_questions:
        Whether interrogative sentences should be retained.
    remove_duplicates:
        Whether normalized duplicate sentences should be removed.
    """

    BULLET_PATTERN = re.compile(
        r"^\s*(?:[-*•▪]|\d+[.)])\s+"
    )

    HEADING_PATTERN = re.compile(
        r"^\s{0,3}(?:#{1,6}\s+|(?:\*\*|__)).+"
    )

    EMPTY_MARKERS = {
        "",
        "n/a",
        "none",
        "not applicable",
        "no information available",
        "unknown",
    }

    def __init__(
        self,
        min_claim_length: int = DEFAULT_MIN_CLAIM_LENGTH,
        max_claim_length: int = DEFAULT_MAX_CLAIM_LENGTH,
        preserve_questions: bool = False,
        remove_duplicates: bool = True,
    ) -> None:
        if min_claim_length < 1:
            raise ValueError("min_claim_length must be positive")

        if max_claim_length < min_claim_length:
            raise ValueError(
                "max_claim_length must be >= min_claim_length"
            )

        self.min_claim_length = min_claim_length
        self.max_claim_length = max_claim_length
        self.preserve_questions = preserve_questions
        self.remove_duplicates = remove_duplicates

    @staticmethod
    def normalize_response(response: str) -> str:
        """Normalize whitespace without altering sentence meaning."""
        if not isinstance(response, str):
            raise TypeError("response must be a string")

        response = response.replace("\r\n", "\n")
        response = response.replace("\r", "\n")
        response = response.replace("\t", " ")

        response = re.sub(r"[ ]{2,}", " ", response)

        return response.strip()

    @staticmethod
    def _normalize_for_comparison(text: str) -> str:
        """Create a normalized representation for duplicate detection."""
        text = text.casefold()
        text = re.sub(r"[^\w\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @staticmethod
    def _make_claim_id(text: str, sentence_index: int) -> str:
        """Generate a stable identifier for an extracted claim."""
        payload = f"{sentence_index}:{text}".encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:16]
        return f"claim_{digest}"

    @staticmethod
    def _remove_markdown_formatting(text: str) -> str:
        """Remove common inline Markdown formatting."""
        text = re.sub(r"`([^`]*)`", r"\1", text)
        text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
        text = re.sub(r"__(.*?)__", r"\1", text)
        text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", text)
        text = re.sub(r"(?<!_)_([^_]+)_(?!_)", r"\1", text)
        return text.strip()

    @staticmethod
    def _split_sentences(text: str) -> list[tuple[str, int, int]]:
        """
        Split text into sentence-like units while preserving offsets.

        Handles common abbreviations, decimal numbers, and bullet lists.
        It deliberately avoids aggressive linguistic segmentation.
        """
        units: list[tuple[str, int, int]] = []

        # Split at line boundaries first, preserving original positions.
        line_offset = 0

        for line in text.splitlines(keepends=True):
            content = line.rstrip("\r\n")

            if not content.strip():
                line_offset += len(line)
                continue

            bullet_match = ClaimExtractor.BULLET_PATTERN.match(content)

            if bullet_match:
                content_start = line_offset + bullet_match.end()
                content = content[bullet_match.end():]
            else:
                content_start = line_offset

            # Sentence-ending punctuation followed by whitespace and
            # an uppercase letter, digit, quotation mark, or opening bracket.
            pattern = re.compile(
                r'(?<=[.!?])(?=\s+(?:["\'(\[]?[A-Z0-9]))'
            )

            boundaries = [
                match.start()
                for match in pattern.finditer(content)
            ]

            # Do not split common abbreviations.
            protected = {
                "mr.", "mrs.", "ms.", "dr.", "prof.",
                "e.g.", "i.e.", "etc.", "vs.", "fig.",
                "no.", "approx.", "u.s.", "u.k.",
            }

            filtered_boundaries = []

            for boundary in boundaries:
                prefix = content[:boundary].rstrip()
                previous_token = (
                    prefix.split()[-1].casefold()
                    if prefix.split()
                    else ""
                )

                if previous_token in protected:
                    continue

                # Avoid splitting decimal numbers.
                if (
                    boundary > 0
                    and boundary < len(content)
                    and content[boundary - 1].isdigit()
                    and content[boundary + 1:boundary + 2].isdigit()
                ):
                    continue

                filtered_boundaries.append(boundary)

            start = 0

            for boundary in filtered_boundaries:
                sentence = content[start:boundary].strip()

                if sentence:
                    left_trim = len(content[start:boundary]) - len(
                        content[start:boundary].lstrip()
                    )
                    right_trimmed = content[start:boundary].rstrip()

                    actual_start = content_start + start + left_trim
                    actual_end = content_start + start + len(right_trimmed)

                    units.append(
                        (sentence, actual_start, actual_end)
                    )

                start = boundary

            remainder = content[start:].strip()

            if remainder:
                left_trim = len(content[start:]) - len(
                    content[start:].lstrip()
                )
                actual_start = content_start + start + left_trim
                actual_end = content_start + len(content.rstrip())

                units.append(
                    (remainder, actual_start, actual_end)
                )

            line_offset += len(line)

        return units

    def _is_candidate(self, text: str) -> bool:
        """Check whether a sentence is suitable for claim verification."""
        normalized = text.strip()
        comparison = self._normalize_for_comparison(normalized)

        if comparison in self.EMPTY_MARKERS:
            return False

        if len(normalized) < self.min_claim_length:
            return False

        if len(normalized) > self.max_claim_length:
            return False

        if not self.preserve_questions and normalized.endswith("?"):
            return False

        if normalized.startswith(("#", "```")):
            return False

        if self.HEADING_PATTERN.match(normalized):
            return False

        # Exclude standalone section labels and fragments.
        if normalized.endswith(":"):
            return False

        if not re.search(r"[A-Za-z0-9]", normalized):
            return False

        return True

    def extract(
        self,
        response: str,
        max_claims: int | None = None,
    ) -> list[ExtractedClaim]:
        """
        Extract candidate claims from one generated response.

        Returns claims in their original response order.
        """
        if max_claims is not None and max_claims < 1:
            raise ValueError("max_claims must be positive")

        normalized_response = self.normalize_response(response)

        if not normalized_response:
            return []

        raw_units = self._split_sentences(normalized_response)

        claims: list[ExtractedClaim] = []
        seen: set[str] = set()

        for sentence_index, (raw_text, start, end) in enumerate(
            raw_units
        ):
            cleaned = self._remove_markdown_formatting(raw_text)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()

            if not self._is_candidate(cleaned):
                continue

            comparison_key = self._normalize_for_comparison(cleaned)

            if self.remove_duplicates and comparison_key in seen:
                continue

            seen.add(comparison_key)

            claim = ExtractedClaim(
                claim_id=self._make_claim_id(
                    cleaned,
                    sentence_index,
                ),
                text=cleaned,
                sentence_index=sentence_index,
                start_char=start,
                end_char=end,
                source_text=raw_text.strip(),
            )

            claims.append(claim)

            if max_claims is not None and len(claims) >= max_claims:
                break

        return claims

    def extract_texts(
        self,
        response: str,
        max_claims: int | None = None,
    ) -> list[str]:
        """Return extracted claims as plain strings."""
        return [
            claim.text
            for claim in self.extract(
                response,
                max_claims=max_claims,
            )
        ]

    def extract_batch(
        self,
        responses: Sequence[str],
        max_claims_per_response: int | None = None,
    ) -> list[list[ExtractedClaim]]:
        """Extract claims from multiple generated responses."""
        return [
            self.extract(
                response,
                max_claims=max_claims_per_response,
            )
            for response in responses
        ]

    def extract_from_record(
        self,
        record: dict[str, Any],
        response_field: str = "prediction",
        max_claims: int | None = None,
    ) -> dict[str, Any]:
        """
        Extract claims from a prediction record.

        The original record is preserved; extracted claims are added
        under the 'extracted_claims' field.
        """
        if response_field not in record:
            raise KeyError(
                f"Record does not contain field: {response_field}"
            )

        response = record[response_field]

        if not isinstance(response, str):
            raise TypeError(
                f"{response_field} must contain a string"
            )

        output = dict(record)
        output["extracted_claims"] = [
            claim.to_dict()
            for claim in self.extract(
                response,
                max_claims=max_claims,
            )
        ]

        return output


def extract_claims(
    response: str,
    max_claims: int | None = None,
) -> list[dict[str, Any]]:
    """Convenience interface for extracting claims from a response."""
    extractor = ClaimExtractor()

    return [
        claim.to_dict()
        for claim in extractor.extract(
            response,
            max_claims=max_claims,
        )
    ]
