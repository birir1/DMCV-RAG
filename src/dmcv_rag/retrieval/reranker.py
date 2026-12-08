"""
Cross-encoder reranking for DMCV-RAG.

Uses BAAI/bge-reranker-large to score query-document relevance.
Higher scores indicate greater relevance.

The reranker accepts documents returned by DenseRetriever and preserves
their original metadata and retrieval scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from sentence_transformers import CrossEncoder


DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-large"
DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 16


@dataclass
class RerankResult:
    """A document ranked by cross-encoder relevance."""

    rank: int
    score: float
    document: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable representation."""
        return {
            "rank": self.rank,
            "score": self.score,
            "document": self.document,
        }


class CrossEncoderReranker:
    """
    Cross-encoder reranker for retrieved evidence.

    Parameters
    ----------
    model_name:
        Hugging Face cross-encoder model identifier.
    device:
        Inference device. Defaults to CUDA when available.
    batch_size:
        Number of query-document pairs processed per batch.
    max_length:
        Maximum token sequence length.
    trust_remote_code:
        Whether to trust custom model code.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
        trust_remote_code: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        if max_length < 8:
            raise ValueError("max_length must be at least 8")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device requested but CUDA is unavailable: {device}"
            )

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length

        self.model = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
            trust_remote_code=trust_remote_code,
        )

        self.model.eval()

    @staticmethod
    def _extract_text(document: dict[str, Any]) -> str:
        """Extract textual content from a retrieved document."""
        metadata = document.get("metadata", document)

        if not isinstance(metadata, dict):
            raise TypeError("Document metadata must be a dictionary")

        for field in ("text", "content", "passage"):
            value = metadata.get(field)

            if isinstance(value, str) and value.strip():
                return value.strip()

        raise ValueError(
            "Document has no usable text, content, or passage field"
        )

    @staticmethod
    def _validate_query(query: str) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        return query.strip()

    def score(
        self,
        query: str,
        documents: Sequence[dict[str, Any]],
    ) -> list[float]:
        """
        Calculate cross-encoder relevance scores.

        Returns scores in the same order as the input documents.
        """
        query = self._validate_query(query)

        if not documents:
            return []

        pairs = [
            (query, self._extract_text(document))
            for document in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        scores = np.asarray(scores, dtype=np.float32).reshape(-1)

        if len(scores) != len(documents):
            raise RuntimeError(
                "Reranker returned an unexpected number of scores"
            )

        if not np.isfinite(scores).all():
            raise RuntimeError("Reranker produced non-finite scores")

        return [float(value) for value in scores]

    def rerank(
        self,
        query: str,
        documents: Sequence[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Rerank retrieved documents and return ranked dictionaries.

        Input documents are not modified.

        Each result contains:
            rank
            score
            document
        """
        query = self._validate_query(query)

        if not documents:
            return []

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be at least 1")

        scores = self.score(query, documents)

        ranked_indices = sorted(
            range(len(documents)),
            key=lambda index: scores[index],
            reverse=True,
        )

        if top_k is not None:
            ranked_indices = ranked_indices[:top_k]

        results = []

        for rank, index in enumerate(ranked_indices, start=1):
            results.append(
                RerankResult(
                    rank=rank,
                    score=scores[index],
                    document=dict(documents[index]),
                ).to_dict()
            )

        return results

    def rerank_batch(
        self,
        queries: Sequence[str],
        document_batches: Sequence[Sequence[dict[str, Any]]],
        top_k: int | None = None,
    ) -> list[list[dict[str, Any]]]:
        """
        Rerank multiple independent query-document groups.

        Each query is paired with its corresponding document group.
        """
        if len(queries) != len(document_batches):
            raise ValueError(
                "queries and document_batches must have equal lengths"
            )

        return [
            self.rerank(query, documents, top_k=top_k)
            for query, documents in zip(queries, document_batches)
        ]

    def rerank_retrieval_results(
        self,
        query: str,
        retrieval_results: Sequence[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Rerank DenseRetriever search results.

        The original retrieval score is retained inside each document.
        The new cross-encoder score is returned separately.
        """
        return self.rerank(
            query=query,
            documents=retrieval_results,
            top_k=top_k,
        )


# Convenient functional interface.

def rerank_documents(
    query: str,
    documents: Sequence[dict[str, Any]],
    model_name: str = DEFAULT_RERANKER_MODEL,
    top_k: int | None = None,
    device: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[dict[str, Any]]:
    """Load a reranker and rerank a document collection."""
    reranker = CrossEncoderReranker(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
    )

    return reranker.rerank(
        query=query,
        documents=documents,
        top_k=top_k,
    )
