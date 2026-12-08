import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dmcv_rag.retrieval.dense_retriever import DenseRetriever

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

DATASETS = ["fever", "hotpotqa", "musique", "qasper", "ragtruth"]


def build_index(dataset, batch_size=32):
    corpus = (
        PROJECT_ROOT / "data" / "processed" / "corpora"
        / dataset / "corpus.jsonl"
    )
    output = PROJECT_ROOT / "data" / "indexes" / dataset

    if not corpus.is_file() or corpus.stat().st_size == 0:
        return {"dataset": dataset, "status": "SKIPPED",
                "reason": "Missing or empty corpus"}

    print(f"\n[{dataset}] Loading embedding model and initializing index...")
    start = time.time()

    retriever = DenseRetriever()
    batch = []
    records = 0
    indexed = 0

    with corpus.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            item = json.loads(line)
            text = item.get("text")
            identifier = item.get("id")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Invalid passage text at {corpus}:{line_number}"
                )

            if not identifier:
                raise ValueError(
                    f"Missing passage ID at {corpus}:{line_number}"
                )

            batch.append({
                "id": str(identifier),
                "text": text.strip(),
                "dataset": item.get("dataset", dataset),
                "source_split": item.get("source_split"),
                "source_record_id": item.get("source_record_id"),
                "source_document_id": item.get("source_document_id"),
                "title": item.get("title"),
                "metadata": item.get("metadata", {}),
            })

            records += 1

            if len(batch) >= 512:
                indexed += retriever.add_documents(
                    batch,
                    batch_size=batch_size,
                )
                batch.clear()

                if records % 10000 < 512:
                    print(
                        f"[{dataset}] Processed {records:,} passages; "
                        f"indexed {indexed:,}"
                    )

    if batch:
        indexed += retriever.add_documents(
            batch,
            batch_size=batch_size,
        )

    if indexed == 0 or retriever.size == 0:
        raise RuntimeError(
            f"{dataset}: refusing to save an empty FAISS index"
        )

    if indexed != records or retriever.size != indexed:
        raise RuntimeError(
            f"{dataset}: count mismatch: records={records}, "
            f"added={indexed}, index_size={retriever.size}"
        )

    output.mkdir(parents=True, exist_ok=True)
    retriever.save_index(output)

    result = {
        "dataset": dataset,
        "status": "SUCCESS",
        "corpus_records": records,
        "indexed_vectors": retriever.size,
        "embedding_model": retriever.model_name,
        "index_directory": str(output),
        "elapsed_seconds": round(time.time() - start, 2),
    }

    (output / "build_report.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(
        f"[{dataset}] SUCCESS: {retriever.size:,} vectors "
        f"({result['elapsed_seconds']:.1f}s)"
    )

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets", nargs="+",
        choices=DATASETS,
        default=["hotpotqa", "musique", "qasper"],
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    results = []

    for dataset in args.datasets:
        try:
            results.append(build_index(dataset, args.batch_size))
        except Exception as exc:
            print(f"[{dataset}] FAILED: {exc}")
            results.append({
                "dataset": dataset,
                "status": "FAILED",
                "reason": str(exc),
            })
            break

    report = PROJECT_ROOT / "data" / "indexes" / "index_build_summary.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n========== INDEX SUMMARY ==========")
    for item in results:
        print(
            item["dataset"],
            item["status"],
            item.get("indexed_vectors", item.get("reason", "")),
        )

    if any(item["status"] == "FAILED" for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
