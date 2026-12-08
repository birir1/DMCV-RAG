"""
DMCV-RAG retrieval corpus builder.

Extracts textual passages from normalized benchmark training records,
deduplicates documents, and writes retrieval-ready JSONL corpora.

Original benchmark records and annotations are never modified.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

from dmcv_rag.data.loader import (
    DatasetLoader,
    SUPPORTED_DATASETS,
)


class CorpusBuildError(RuntimeError):
    """Raised when retrieval corpus construction fails."""


class CorpusBuilder:
    """Build deduplicated retrieval corpora from benchmark datasets."""

    def __init__(
        self,
        data_dir: str = "data/processed",
        output_dir: str = "data/processed/corpora",
    ):
        self.project_root = Path(__file__).resolve().parents[3]

        self.data_dir = Path(data_dir)
        if not self.data_dir.is_absolute():
            self.data_dir = self.project_root / self.data_dir

        self.output_dir = Path(output_dir)
        if not self.output_dir.is_absolute():
            self.output_dir = self.project_root / self.output_dir

        self.loader = DatasetLoader(
            data_dir=self.data_dir,
            validate=True,
        )

    @staticmethod
    def _document_id(dataset: str, text: str) -> str:
        """Generate a deterministic ID from dataset and passage text."""
        digest = hashlib.sha256(
            text.strip().encode("utf-8")
        ).hexdigest()

        return f"{dataset}_{digest[:24]}"

    @staticmethod
    def _normalize_document(
        dataset: str,
        split: str,
        record_id: str,
        context: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Create a retrieval document from a textual context unit."""
        text = context.get("text")

        if not isinstance(text, str) or not text.strip():
            return None

        text = text.strip()

        source_id = (
            context.get("id")
            or context.get("document_id")
            or context.get("page_id")
        )

        document_id = CorpusBuilder._document_id(dataset, text)

        return {
            "id": document_id,
            "text": text,
            "dataset": dataset,
            "source_split": split,
            "source_record_id": record_id,
            "source_document_id": (
                str(source_id) if source_id is not None else None
            ),
            "title": context.get("title"),
            "metadata": {
                key: value
                for key, value in context.items()
                if key not in {
                    "id",
                    "text",
                    "content",
                    "passage",
                    "source_record_id",
                }
            },
        }

    def build(
        self,
        dataset: str,
        split: str = "train",
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Build one benchmark retrieval corpus.

        Deduplication is based on exact normalized passage text.
        The first occurrence is retained with its provenance.
        """
        if dataset not in SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset: {dataset}"
            )

        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative or None")

        output_path = (
            self.output_dir / dataset / "corpus.jsonl"
        )
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        seen_hashes = set()
        task_counts = Counter()

        records_read = 0
        documents_written = 0
        duplicate_documents = 0
        records_without_context = 0
        invalid_context_units = 0

        temporary_path = output_path.with_suffix(".jsonl.tmp")

        try:
            with temporary_path.open(
                "w",
                encoding="utf-8",
            ) as output_file:

                for record in self.loader.iter_records(
                    dataset=dataset,
                    split=split,
                    limit=limit,
                    skip_invalid=False,
                ):
                    records_read += 1

                    contexts = self.loader.get_context_units(record)

                    if not contexts:
                        records_without_context += 1
                        continue

                    for context in contexts:
                        document = self._normalize_document(
                            dataset=dataset,
                            split=split,
                            record_id=record["record_id"],
                            context=context,
                        )

                        if document is None:
                            invalid_context_units += 1
                            continue

                        text_hash = hashlib.sha256(
                            document["text"].encode("utf-8")
                        ).hexdigest()

                        if text_hash in seen_hashes:
                            duplicate_documents += 1
                            continue

                        seen_hashes.add(text_hash)

                        output_file.write(
                            json.dumps(
                                document,
                                ensure_ascii=False,
                            ) + "\n"
                        )

                        documents_written += 1

                        task_counts[
                            record.get("task_type", "unknown")
                        ] += 1

            temporary_path.replace(output_path)

        except Exception as exc:
            if temporary_path.exists():
                temporary_path.unlink()

            raise CorpusBuildError(
                f"Failed to build {dataset} corpus: {exc}"
            ) from exc

        report = {
            "dataset": dataset,
            "source_split": split,
            "source_file": str(
                self.loader.get_split_path(dataset, split)
            ),
            "corpus_file": str(output_path),
            "records_read": records_read,
            "documents_written": documents_written,
            "duplicate_documents": duplicate_documents,
            "records_without_context": records_without_context,
            "invalid_context_units": invalid_context_units,
            "task_types": dict(task_counts),
            "corpus_size_bytes": output_path.stat().st_size,
            "build_successful": True,
        }

        report_path = output_path.parent / "build_report.json"

        report_path.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        return report

    def build_all(
        self,
        split: str = "train",
        limit_per_dataset: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Build corpora for all supported benchmarks."""
        results = {}

        for dataset in SUPPORTED_DATASETS:
            results[dataset] = self.build(
                dataset=dataset,
                split=split,
                limit=limit_per_dataset,
            )

        total_documents = sum(
            result["documents_written"]
            for result in results.values()
        )

        total_duplicates = sum(
            result["duplicate_documents"]
            for result in results.values()
        )

        summary = {
            "source_split": split,
            "benchmark_count": len(results),
            "total_documents": total_documents,
            "total_duplicates": total_duplicates,
            "benchmarks": results,
        }

        summary_path = self.output_dir / "corpus_build_summary.json"
        summary_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        summary_path.write_text(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        return summary


def build_corpus(
    dataset: str,
    split: str = "train",
    data_dir: str = "data/processed",
    output_dir: str = "data/processed/corpora",
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Convenience function for building one retrieval corpus."""
    builder = CorpusBuilder(
        data_dir=data_dir,
        output_dir=output_dir,
    )

    return builder.build(
        dataset=dataset,
        split=split,
        limit=limit,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build DMCV-RAG retrieval corpora."
    )

    parser.add_argument(
        "--dataset",
        choices=list(SUPPORTED_DATASETS) + ["all"],
        default="all",
    )

    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="train",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    builder = CorpusBuilder()

    if args.dataset == "all":
        result = builder.build_all(
            split=args.split,
            limit_per_dataset=args.limit,
        )
    else:
        result = builder.build(
            dataset=args.dataset,
            split=args.split,
            limit=args.limit,
        )

    print(json.dumps(result, indent=2, ensure_ascii=False))
