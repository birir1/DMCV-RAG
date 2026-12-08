
"""
FAISS dense vector index for DMCV-RAG.

The index stores L2-normalized BGE embeddings and uses FAISS
IndexFlatIP. For normalized vectors, inner-product similarity
is equivalent to cosine similarity.

Responsibilities:
    - Build an exact dense index from document embeddings.
    - Add embeddings in batches.
    - Preserve document metadata and vector alignment.
    - Search using one or more query embeddings.
    - Persist and restore the index and associated metadata.
    - Validate dimensions, identifiers, and stored artifacts.

Expected embedding model:
    BAAI/bge-large-en-v1.5

Expected embedding dimension:
    1024

This module does not generate embeddings. Embedding generation and
document preparation belong to the dense retriever and benchmark
preparation modules.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import faiss
import numpy as np


LOGGER = logging.getLogger(__name__)

DEFAULT_EMBEDDING_DIMENSION = 1024
DEFAULT_BATCH_SIZE = 4096
DEFAULT_INDEX_TYPE = "IndexFlatIP"
DEFAULT_METRIC = "cosine_similarity"


@dataclass(frozen=True)
class SearchResult:
    """One retrieved document and its similarity score."""

    index: int
    score: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "score": self.score,
            "metadata": self.metadata,
        }


class FAISSIndex:
    """
    Exact dense vector index backed by FAISS IndexFlatIP.

    All vectors are converted to float32 and L2-normalized before
    insertion. Query vectors receive the same normalization.

    Metadata entries are stored in insertion order. Their positions
    must always correspond to the vector positions in the FAISS index.
    """

    INDEX_FILENAME = "index.faiss"
    METADATA_FILENAME = "metadata.jsonl"
    MANIFEST_FILENAME = "manifest.json"

    def __init__(
        self,
        dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
    ) -> None:
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("dimension must be a positive integer")

        self.dimension = dimension
        self.embedding_model = embedding_model

        self.index = faiss.IndexFlatIP(dimension)
        self.metadata: list[dict[str, Any]] = []

        LOGGER.info(
            "Initialized FAISS index: dimension=%d, type=%s",
            self.dimension,
            DEFAULT_INDEX_TYPE,
        )

    @property
    def size(self) -> int:
        """Return the number of indexed vectors."""
        return int(self.index.ntotal)

    @property
    def is_empty(self) -> bool:
        return self.size == 0

    def __len__(self) -> int:
        return self.size

    @staticmethod
    def _normalize_embeddings(
        embeddings: np.ndarray | Sequence[Sequence[float]],
        dimension: int,
    ) -> np.ndarray:
        """
        Convert embeddings to contiguous float32 and L2-normalize them.
        """
        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        if vectors.ndim != 2:
            raise ValueError(
                "Embeddings must be a two-dimensional array "
                f"or a single vector; received shape {vectors.shape}"
            )

        if vectors.shape[1] != dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {dimension}, "
                f"received {vectors.shape[1]}"
            )

        if vectors.shape[0] == 0:
            raise ValueError("Cannot index an empty embedding batch")

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain NaN or infinite values")

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms <= 1e-12):
            raise ValueError(
                "Zero-norm embeddings cannot be normalized"
            )

        vectors = vectors / norms[:, np.newaxis]

        return np.ascontiguousarray(vectors, dtype=np.float32)

    @staticmethod
    def _validate_metadata(
        metadata: Sequence[dict[str, Any]],
        expected_count: int,
    ) -> list[dict[str, Any]]:
        """Validate and copy metadata entries."""
        if len(metadata) != expected_count:
            raise ValueError(
                f"Metadata count ({len(metadata)}) does not match "
                f"embedding count ({expected_count})"
            )

        validated = []

        for position, item in enumerate(metadata):
            if not isinstance(item, dict):
                raise TypeError(
                    f"Metadata at position {position} must be a dictionary"
                )

            if not any(
                key in item
                for key in ("record_id", "unit_id", "document_id", "id")
            ):
                raise ValueError(
                    f"Metadata at position {position} must contain "
                    "record_id, unit_id, document_id, or id"
                )

            # Ensure metadata can be safely persisted as JSON.
            try:
                json.dumps(item, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Metadata at position {position} is not JSON serializable"
                ) from exc

            validated.append(dict(item))

        return validated

    def add(
        self,
        embeddings: np.ndarray | Sequence[Sequence[float]],
        metadata: Sequence[dict[str, Any]],
    ) -> int:
        """
        Add embeddings and corresponding metadata.

        Returns:
            Number of vectors added.
        """
        vectors = self._normalize_embeddings(
            embeddings,
            self.dimension,
        )

        validated_metadata = self._validate_metadata(
            metadata,
            vectors.shape[0],
        )

        existing_ids = {
            self._metadata_identifier(item)
            for item in self.metadata
        }

        incoming_ids = [
            self._metadata_identifier(item)
            for item in validated_metadata
        ]

        if len(set(incoming_ids)) != len(incoming_ids):
            raise ValueError(
                "Duplicate metadata identifiers found in the incoming batch"
            )

        duplicate_ids = existing_ids.intersection(incoming_ids)

        if duplicate_ids:
            examples = sorted(duplicate_ids)[:5]
            raise ValueError(
                f"Metadata identifiers already exist in the index: {examples}"
            )

        self.index.add(vectors)
        self.metadata.extend(validated_metadata)

        if self.size != len(self.metadata):
            raise RuntimeError(
                "FAISS vector count and metadata count are inconsistent"
            )

        LOGGER.info(
            "Added %d vectors; total indexed vectors: %d",
            vectors.shape[0],
            self.size,
        )

        return int(vectors.shape[0])

    @staticmethod
    def _metadata_identifier(metadata: dict[str, Any]) -> str:
        """Return the stable identifier used to detect duplicates."""
        for key in ("unit_id", "document_id", "record_id", "id"):
            value = metadata.get(key)

            if value is not None:
                return str(value)

        raise ValueError("Metadata has no usable identifier")

    def build(
        self,
        embeddings: np.ndarray | Sequence[Sequence[float]],
        metadata: Sequence[dict[str, Any]],
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        """
        Build the index from an embedding matrix in batches.

        This method requires an empty index. Use add() when extending
        an existing index.
        """
        if not self.is_empty:
            raise RuntimeError(
                "build() requires an empty index. "
                "Create a new FAISSIndex or use add()."
            )

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError(
                f"Expected a 2D embedding matrix, got {vectors.shape}"
            )

        if vectors.shape[0] != len(metadata):
            raise ValueError(
                "Embedding count and metadata count do not match"
            )

        total = vectors.shape[0]

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)

            self.add(
                vectors[start:end],
                metadata[start:end],
            )

            LOGGER.info(
                "Index construction progress: %d/%d",
                end,
                total,
            )

        return self.size

    def search(
        self,
        query_embeddings: np.ndarray | Sequence[Sequence[float]],
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[list[dict[str, Any]]]:
        """
        Retrieve the top-k nearest indexed documents for each query.

        Args:
            query_embeddings:
                One query vector or a matrix of query vectors.
            top_k:
                Maximum number of results per query.
            score_threshold:
                Optional minimum cosine similarity.

        Returns:
            A list for each query. Each result contains:
                - index
                - score
                - metadata

            Results are sorted by descending similarity.
        """
        if self.is_empty:
            raise RuntimeError("Cannot search an empty FAISS index")

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if score_threshold is not None:
            if not np.isfinite(score_threshold):
                raise ValueError("score_threshold must be finite")

            if not -1.0 <= score_threshold <= 1.0:
                raise ValueError(
                    "Cosine similarity threshold must be between -1 and 1"
                )

        queries = self._normalize_embeddings(
            query_embeddings,
            self.dimension,
        )

        effective_k = min(top_k, self.size)

        scores, indices = self.index.search(
            queries,
            effective_k,
        )

        all_results: list[list[dict[str, Any]]] = []

        for query_scores, query_indices in zip(scores, indices):
            query_results = []

            for score, vector_index in zip(
                query_scores,
                query_indices,
            ):
                vector_index = int(vector_index)

                if vector_index < 0:
                    continue

                score = float(score)

                if (
                    score_threshold is not None
                    and score < score_threshold
                ):
                    continue

                if vector_index >= len(self.metadata):
                    raise RuntimeError(
                        "FAISS returned an index outside metadata bounds"
                    )

                result = SearchResult(
                    index=vector_index,
                    score=score,
                    metadata=self.metadata[vector_index],
                )

                query_results.append(result.to_dict())

            all_results.append(query_results)

        return all_results

    def save(self, directory: str | Path) -> Path:
        """
        Persist the FAISS index, metadata, and manifest.

        Files:
            index.faiss
            metadata.jsonl
            manifest.json

        Writes temporary files first and then replaces destination files.
        """
        if self.size != len(self.metadata):
            raise RuntimeError(
                "Cannot save: FAISS vector count and metadata count differ"
            )

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        index_path = directory / self.INDEX_FILENAME
        metadata_path = directory / self.METADATA_FILENAME
        manifest_path = directory / self.MANIFEST_FILENAME

        index_fd, index_temp_name = tempfile.mkstemp(
            prefix="index_",
            suffix=".faiss.tmp",
            dir=directory,
        )
        os.close(index_fd)

        metadata_fd, metadata_temp_name = tempfile.mkstemp(
            prefix="metadata_",
            suffix=".jsonl.tmp",
            dir=directory,
        )
        os.close(metadata_fd)

        manifest_fd, manifest_temp_name = tempfile.mkstemp(
            prefix="manifest_",
            suffix=".json.tmp",
            dir=directory,
        )
        os.close(manifest_fd)

        index_temp = Path(index_temp_name)
        metadata_temp = Path(metadata_temp_name)
        manifest_temp = Path(manifest_temp_name)

        try:
            faiss.write_index(self.index, str(index_temp))

            with metadata_temp.open(
                "w",
                encoding="utf-8",
            ) as file:
                for item in self.metadata:
                    file.write(
                        json.dumps(
                            item,
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                    )
                    file.write("\n")

            index_hash = self._sha256(index_temp)
            metadata_hash = self._sha256(metadata_temp)

            manifest = {
                "format_version": 1,
                "index_type": DEFAULT_INDEX_TYPE,
                "metric": DEFAULT_METRIC,
                "dimension": self.dimension,
                "embedding_model": self.embedding_model,
                "vector_count": self.size,
                "metadata_count": len(self.metadata),
                "normalized_embeddings": True,
                "index_file": self.INDEX_FILENAME,
                "metadata_file": self.METADATA_FILENAME,
                "index_sha256": index_hash,
                "metadata_sha256": metadata_hash,
            }

            with manifest_temp.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    manifest,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )
                file.write("\n")

            os.replace(index_temp, index_path)
            os.replace(metadata_temp, metadata_path)
            os.replace(manifest_temp, manifest_path)

        except Exception:
            for temporary_file in (
                index_temp,
                metadata_temp,
                manifest_temp,
            ):
                temporary_file.unlink(missing_ok=True)

            raise

        LOGGER.info(
            "Saved FAISS index: %s (%d vectors)",
            directory,
            self.size,
        )

        return directory

    @classmethod
    def load(
        cls,
        directory: str | Path,
        verify_checksums: bool = True,
    ) -> "FAISSIndex":
        """
        Load a persisted FAISS index and its metadata.

        Checksum validation is enabled by default.
        """
        directory = Path(directory)

        index_path = directory / cls.INDEX_FILENAME
        metadata_path = directory / cls.METADATA_FILENAME
        manifest_path = directory / cls.MANIFEST_FILENAME

        for path in (index_path, metadata_path, manifest_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required FAISS artifact not found: {path}"
                )

        with manifest_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            manifest = json.load(file)

        if manifest.get("format_version") != 1:
            raise ValueError(
                "Unsupported FAISS index format version"
            )

        if manifest.get("index_type") != DEFAULT_INDEX_TYPE:
            raise ValueError(
                f"Unsupported index type: {manifest.get('index_type')}"
            )

        if verify_checksums:
            expected_index_hash = manifest.get("index_sha256")
            expected_metadata_hash = manifest.get("metadata_sha256")

            if expected_index_hash != cls._sha256(index_path):
                raise ValueError("FAISS index checksum mismatch")

            if expected_metadata_hash != cls._sha256(metadata_path):
                raise ValueError("Metadata checksum mismatch")

        dimension = int(manifest["dimension"])

        instance = cls(
            dimension=dimension,
            embedding_model=manifest.get(
                "embedding_model",
                "unknown",
            ),
        )

        instance.index = faiss.read_index(str(index_path))

        metadata = []

        with metadata_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    raise ValueError(
                        f"Blank metadata line at {line_number}"
                    )

                item = json.loads(line)

                if not isinstance(item, dict):
                    raise ValueError(
                        f"Invalid metadata entry at line {line_number}"
                    )

                metadata.append(item)

        instance.metadata = metadata

        expected_count = int(manifest["vector_count"])

        if instance.index.d != dimension:
            raise ValueError(
                "Loaded FAISS dimension does not match manifest"
            )

        if instance.size != expected_count:
            raise ValueError(
                "Loaded FAISS vector count does not match manifest"
            )

        if len(instance.metadata) != expected_count:
            raise ValueError(
                "Loaded metadata count does not match manifest"
            )

        identifiers = [
            instance._metadata_identifier(item)
            for item in instance.metadata
        ]

        if len(set(identifiers)) != len(identifiers):
            raise ValueError(
                "Loaded metadata contains duplicate identifiers"
            )

        LOGGER.info(
            "Loaded FAISS index: %s (%d vectors, dimension=%d)",
            directory,
            instance.size,
            instance.dimension,
        )

        return instance

    @staticmethod
    def _sha256(path: Path) -> str:
        """Calculate a file's SHA256 digest."""
        digest = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def get_metadata(self, vector_index: int) -> dict[str, Any]:
        """Return metadata for a vector position."""
        if not 0 <= vector_index < self.size:
            raise IndexError(
                f"Vector index {vector_index} is out of range"
            )

        return self.metadata[vector_index]

    def get_manifest(self) -> dict[str, Any]:
        """Return the current in-memory index specification."""
        return {
            "index_type": DEFAULT_INDEX_TYPE,
            "metric": DEFAULT_METRIC,
            "dimension": self.dimension,
            "embedding_model": self.embedding_model,
            "vector_count": self.size,
            "metadata_count": len(self.metadata),
            "normalized_embeddings": True,
        }


def build_faiss_index(
    embeddings: np.ndarray | Sequence[Sequence[float]],
    metadata: Sequence[dict[str, Any]],
    output_dir: str | Path,
    dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    embedding_model: str = "BAAI/bge-large-en-v1.5",
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> FAISSIndex:
    """
    Convenience function to construct and save a FAISS index.
    """
    index = FAISSIndex(
        dimension=dimension,
        embedding_model=embedding_model,
    )

    index.build(
        embeddings=embeddings,
        metadata=metadata,
        batch_size=batch_size,
    )

    index.save(output_dir)

    return index
