
"""
Dense retrieval module for DMCV-RAG.

Embedding model:
    BAAI/bge-large-en-v1.5

Embedding dimension:
    1024

Vector index:
    FAISS IndexFlatIP with L2-normalized vectors.

Responsibilities:
    - Encode documents and queries using BGE.
    - Build a dense index from prepared benchmark records.
    - Extract context units from normalized JSONL records.
    - Retrieve top-k relevant passages.
    - Preserve dataset and source-record provenance.
    - Save and load persistent FAISS indexes.

The module does not perform reranking. Cross-encoder reranking is
implemented separately in retrieval/reranker.py.
"""

from __future__ import annotations

import json
import logging

from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from dmcv_rag.retrieval.faiss_index import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_BATCH_SIZE,
    FAISSIndex,
)


LOGGER = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"

# BGE retrieval instruction for query embeddings.
# Document embeddings are encoded without this instruction.
DEFAULT_QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


class DenseRetriever:
    """
    Dense passage retriever using BGE embeddings and FAISS.

    The retriever owns the embedding model and delegates vector
    storage and similarity search to FAISSIndex.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        batch_size: int = 64,
        query_instruction: str | None = DEFAULT_QUERY_INSTRUCTION,
        index: FAISSIndex | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self.model_name = model_name
        self.batch_size = batch_size
        self.query_instruction = query_instruction

        LOGGER.info("Loading embedding model: %s", model_name)

        self.model = SentenceTransformer(
            model_name,
            device=device,
            trust_remote_code=trust_remote_code,
        )

        self.dimension = int(
            self.model.get_sentence_embedding_dimension()
        )

        if self.dimension != DEFAULT_EMBEDDING_DIMENSION:
            raise ValueError(
                f"Unexpected embedding dimension: {self.dimension}. "
                f"Expected {DEFAULT_EMBEDDING_DIMENSION} for "
                f"{DEFAULT_EMBEDDING_MODEL}."
            )

        self.index = index or FAISSIndex(
            dimension=self.dimension,
            embedding_model=self.model_name,
        )

        if self.index.dimension != self.dimension:
            raise ValueError(
                "Embedding model dimension does not match FAISS index: "
                f"{self.dimension} != {self.index.dimension}"
            )

        if (
            self.index.embedding_model != self.model_name
            and self.index.embedding_model != "unknown"
        ):
            raise ValueError(
                "Embedding model does not match the loaded index: "
                f"{self.model_name} != {self.index.embedding_model}"
            )

        LOGGER.info(
            "DenseRetriever initialized: model=%s, dimension=%d, "
            "device=%s, indexed_vectors=%d",
            self.model_name,
            self.dimension,
            self.model.device,
            self.index.size,
        )

    @property
    def size(self) -> int:
        """Number of passages in the FAISS index."""
        return self.index.size

    @property
    def is_indexed(self) -> bool:
        return not self.index.is_empty

    def encode_documents(
        self,
        texts: str | Sequence[str],
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """
        Encode documents without a query instruction.

        Returns:
            Float32 matrix with shape (number_of_texts, 1024).
        """
        if isinstance(texts, str):
            texts = [texts]
        else:
            texts = list(texts)

        if not texts:
            raise ValueError("Cannot encode an empty document collection")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError(
                "Every document must be a non-empty string"
            )

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size or self.batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=True,
            precision="float32",
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        if embeddings.shape[1] != self.dimension:
            raise RuntimeError(
                "Unexpected document embedding dimension: "
                f"{embeddings.shape[1]}"
            )

        return np.ascontiguousarray(embeddings)

    def encode_queries(
        self,
        queries: str | Sequence[str],
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """
        Encode search queries using the configured BGE instruction.

        Returns:
            Float32 matrix with shape (number_of_queries, 1024).
        """
        if isinstance(queries, str):
            queries = [queries]
        else:
            queries = list(queries)

        if not queries:
            raise ValueError("Cannot encode an empty query collection")

        if any(not isinstance(query, str) or not query.strip() for query in queries):
            raise ValueError("Every query must be a non-empty string")

        if self.query_instruction:
            encoded_queries = [
                self.query_instruction + query.strip()
                for query in queries
            ]
        else:
            encoded_queries = [query.strip() for query in queries]

        embeddings = self.model.encode(
            encoded_queries,
            batch_size=batch_size or self.batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=True,
            precision="float32",
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        if embeddings.shape[1] != self.dimension:
            raise RuntimeError(
                "Unexpected query embedding dimension: "
                f"{embeddings.shape[1]}"
            )

        return np.ascontiguousarray(embeddings)

    @staticmethod
    def _validate_document(
        document: dict[str, Any],
        position: int,
    ) -> tuple[str, dict[str, Any]]:
        """
        Extract document text and construct provenance metadata.

        Accepted text fields:
            text
            content
            passage
        """
        if not isinstance(document, dict):
            raise TypeError(
                f"Document at position {position} must be a dictionary"
            )

        text = None

        for field in ("text", "content", "passage"):
            value = document.get(field)

            if isinstance(value, str) and value.strip():
                text = value.strip()
                break

        if text is None:
            raise ValueError(
                f"Document at position {position} has no non-empty "
                "text, content, or passage field"
            )

        metadata = {
            key: value
            for key, value in document.items()
            if key not in {"text", "content", "passage"}
        }

        # FAISSIndex requires a stable metadata identifier.
        if not any(
            metadata.get(key) is not None
            for key in ("unit_id", "document_id", "record_id", "id")
        ):
            metadata["document_id"] = f"document-{position}"

        metadata["text"] = text

        return text, metadata

    def add_documents(
        self,
        documents: Sequence[dict[str, Any]],
        batch_size: int | None = None,
    ) -> int:
        """
        Encode and add document dictionaries to the FAISS index.

        Documents are encoded and inserted in batches to avoid
        retaining the entire embedding matrix in memory.
        """
        if not documents:
            raise ValueError("No documents supplied")

        effective_batch_size = batch_size or self.batch_size

        if effective_batch_size <= 0:
            raise ValueError("batch_size must be positive")

        added = 0

        for start in range(0, len(documents), effective_batch_size):
            batch = documents[start:start + effective_batch_size]

            parsed = [
                self._validate_document(document, start + offset)
                for offset, document in enumerate(batch)
            ]

            texts = [item[0] for item in parsed]
            metadata = [item[1] for item in parsed]

            embeddings = self.encode_documents(
                texts,
                batch_size=effective_batch_size,
            )

            added += self.index.add(
                embeddings,
                metadata,
            )

            LOGGER.info(
                "Document indexing progress: %d/%d",
                min(start + len(batch), len(documents)),
                len(documents),
            )

        return added

    @staticmethod
    def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
        """Stream validated JSON objects from a JSONL file."""
        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    raise ValueError(
                        f"Blank line in {path} at line {line_number}"
                    )

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path} at line {line_number}"
                    ) from exc

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected JSON object at {path}:{line_number}"
                    )

                yield record

    @staticmethod
    def _extract_context_documents(
        record: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Extract indexable text units from a normalized benchmark record.

        Sources:
            - inference.context_units
            - inference.source_document
            - supervision.evidence_units when they contain text

        Evidence annotations containing only identifiers are not
        treated as document text.
        """
        inference = record.get("inference") or {}
        supervision = record.get("supervision") or {}

        if not isinstance(inference, dict):
            raise ValueError("Record inference must be a dictionary")

        if not isinstance(supervision, dict):
            raise ValueError("Record supervision must be a dictionary")

        record_id = str(record.get("record_id", ""))
        dataset = str(record.get("dataset", ""))
        split = str(record.get("split", ""))

        documents: list[dict[str, Any]] = []

        context_units = inference.get("context_units") or []

        if not isinstance(context_units, list):
            raise ValueError(
                f"context_units must be a list for record {record_id}"
            )

        for position, unit in enumerate(context_units):
            if not isinstance(unit, dict):
                continue

            text = unit.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            unit_id = unit.get("unit_id")

            if unit_id is None:
                unit_id = f"{record_id}::context::{position}"

            documents.append({
                "unit_id": str(unit_id),
                "record_id": record_id,
                "dataset": dataset,
                "split": split,
                "source_type": unit.get("kind", "context_unit"),
                "page_title": unit.get("page_title") or unit.get("title"),
                "section_title": unit.get("section_title"),
                "text": text.strip(),
            })

        # RAGTruth records contain their source document as a context unit.
        # This fallback supports records whose source is stored separately.
        source_document = inference.get("source_document")

        if (
            not documents
            and isinstance(source_document, str)
            and source_document.strip()
        ):
            documents.append({
                "unit_id": f"{record_id}::source",
                "record_id": record_id,
                "dataset": dataset,
                "split": split,
                "source_type": "source_document",
                "text": source_document.strip(),
            })

        # Include explicitly textual evidence units, but never fabricate
        # evidence text from annotation IDs or page/sentence identifiers.
        evidence_units = supervision.get("evidence_units") or []

        if isinstance(evidence_units, list):
            for position, unit in enumerate(evidence_units):
                if not isinstance(unit, dict):
                    continue

                text = unit.get("text")

                if not isinstance(text, str) or not text.strip():
                    continue

                unit_id = unit.get("unit_id")

                if unit_id is None:
                    unit_id = f"{record_id}::evidence::{position}"

                documents.append({
                    "unit_id": str(unit_id),
                    "record_id": record_id,
                    "dataset": dataset,
                    "split": split,
                    "source_type": "evidence_unit",
                    "page_title": unit.get("page_title"),
                    "text": text.strip(),
                })

        return documents

    def build_from_jsonl(
        self,
        jsonl_path: str | Path,
        batch_size: int | None = None,
        max_records: int | None = None,
    ) -> int:
        """
        Build the index from normalized benchmark JSONL records.

        Context units are extracted and encoded incrementally.

        Args:
            jsonl_path:
                Prepared JSONL dataset file.
            batch_size:
                Number of passages encoded per insertion batch.
            max_records:
                Optional record limit for controlled development tests.

        Returns:
            Number of passages added to the index.

        Important:
            This indexes available textual contexts only. Records
            containing no textual context are skipped.
        """
        path = Path(jsonl_path)

        effective_batch_size = batch_size or self.batch_size

        if effective_batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if max_records is not None and max_records <= 0:
            raise ValueError("max_records must be positive")

        documents: list[dict[str, Any]] = []
        processed_records = 0
        added_documents = 0
        skipped_records = 0

        for record in self._iter_jsonl(path):
            if max_records is not None and processed_records >= max_records:
                break

            extracted = self._extract_context_documents(record)
            processed_records += 1

            if not extracted:
                skipped_records += 1
                continue

            documents.extend(extracted)

            while len(documents) >= effective_batch_size:
                batch = documents[:effective_batch_size]
                documents = documents[effective_batch_size:]

                added_documents += self.add_documents(
                    batch,
                    batch_size=effective_batch_size,
                )

        if documents:
            added_documents += self.add_documents(
                documents,
                batch_size=effective_batch_size,
            )

        LOGGER.info(
            "JSONL indexing completed: file=%s, records=%d, "
            "passages_added=%d, records_without_context=%d",
            path,
            processed_records,
            added_documents,
            skipped_records,
        )

        return added_documents

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the top-k passages for one natural-language query.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        query_embedding = self.encode_queries(query)

        results = self.index.search(
            query_embedding,
            top_k=top_k,
            score_threshold=score_threshold,
        )

        return results[0]

    def search_batch(
        self,
        queries: Sequence[str],
        top_k: int = 5,
        score_threshold: float | None = None,
        batch_size: int | None = None,
    ) -> list[list[dict[str, Any]]]:
        """
        Retrieve passages for multiple queries.

        Query encoding and FAISS search are performed in batches.
        """
        if not queries:
            raise ValueError("queries cannot be empty")

        effective_batch_size = batch_size or self.batch_size

        if effective_batch_size <= 0:
            raise ValueError("batch_size must be positive")

        all_results = []

        for start in range(0, len(queries), effective_batch_size):
            batch = queries[start:start + effective_batch_size]

            query_embeddings = self.encode_queries(
                batch,
                batch_size=effective_batch_size,
            )

            results = self.index.search(
                query_embeddings,
                top_k=top_k,
                score_threshold=score_threshold,
            )

            all_results.extend(results)

        return all_results

    def save_index(self, directory: str | Path) -> Path:
        """Persist the FAISS index and metadata."""
        return self.index.save(directory)

    @classmethod
    def load_index(
        cls,
        directory: str | Path,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        batch_size: int = 64,
        query_instruction: str | None = DEFAULT_QUERY_INSTRUCTION,
        trust_remote_code: bool = False,
    ) -> "DenseRetriever":
        """Load a saved FAISS index and initialize its embedding model."""
        index = FAISSIndex.load(directory)

        return cls(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            query_instruction=query_instruction,
            index=index,
            trust_remote_code=trust_remote_code,
        )
