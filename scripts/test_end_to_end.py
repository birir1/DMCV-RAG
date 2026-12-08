import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")

from dmcv_rag.retrieval import DenseRetriever, CrossEncoderReranker
from dmcv_rag.verification import NLIVerifier
from dmcv_rag.agents import (
    EvidenceAgent,
    CounterfactualAgent,
    VerificationAgent,
    ChallengeAgent,
)
from dmcv_rag.controller import DynamicController

logging.basicConfig(level=logging.INFO)

def make_json_safe(value, active=None):
    """Convert nested objects to JSON-safe data and detect circular references."""
    if active is None:
        active = set()

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, dict):
        object_id = id(value)
        if object_id in active:
            return "[Circular reference]"
        active.add(object_id)
        try:
            return {
                str(key): make_json_safe(item, active)
                for key, item in value.items()
            }
        finally:
            active.remove(object_id)

    if isinstance(value, (list, tuple, set)):
        object_id = id(value)
        if object_id in active:
            return "[Circular reference]"
        active.add(object_id)
        try:
            return [make_json_safe(item, active) for item in value]
        finally:
            active.remove(object_id)

    return str(value)


DATA_FILE = Path("data/processed/hotpotqa/test.jsonl")
INDEX_DIR = Path("data/indexes/hotpotqa")


def extract_text(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("text", "answer", "response", "content"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    return ""


def load_test_record():
    with DATA_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            inference = record.get("inference", {})
            query = extract_text(inference.get("input"))
            if query:
                return record, query
    raise RuntimeError("No usable test question found.")


def main():
    start = time.time()

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)
    if not (INDEX_DIR / "index.faiss").exists():
        raise FileNotFoundError(INDEX_DIR / "index.faiss")

    print("\n[1/6] Loading a real HotpotQA test question...")
    record, query = load_test_record()
    response_id = str(record.get("record_id", "dmcv_rag_test"))
    print("Record ID:", response_id)
    print("Question:", query)

    print("\n[2/6] Loading existing FAISS index...")
    retriever = DenseRetriever.load_index(
        directory=str(INDEX_DIR),
        device="cuda",
    )
    print("Indexed documents:", retriever.index.size)

    print("\n[3/6] Loading reranker and NLI verifier...")
    reranker = CrossEncoderReranker(device="cuda")
    verifier = NLIVerifier(device="cuda")

    print("\n[4/6] Initializing four DMCV-RAG agents...")
    evidence_agent = EvidenceAgent(
        retriever=retriever,
        reranker=reranker,
        verifier=verifier,
        initial_retrieval_depth=15,
        rerank_top_k=5,
    )

    counterfactual_agent = CounterfactualAgent(
        retriever=retriever,
        reranker=reranker,
        verifier=verifier,
        retrieval_depth=5,
        rerank_top_k=5,
    )

    verification_agent = VerificationAgent(
        evidence_agent=evidence_agent,
    )

    challenge_agent = ChallengeAgent(
        evidence_agent=evidence_agent,
        counterfactual_agent=counterfactual_agent,
    )

    print("\n[5/6] Initializing dynamic controller and Qwen generator...")
    controller = DynamicController(
        evidence_agent=evidence_agent,
        counterfactual_agent=counterfactual_agent,
        verification_agent=verification_agent,
        challenge_agent=challenge_agent,
        max_iterations=3,
        max_retrieval_attempts=3,
        max_regeneration_attempts=2,
    )

    print("\n[6/6] Running question retrieval -> generation -> verification...")
    result = controller.run_rag(
        query=query,
        response_id=response_id,
        initial_retrieval_depth=15,
    )

    print("\n========== QUESTION-LEVEL RETRIEVED EVIDENCE ==========")
    for item in result.get("question_level_evidence", []):
        print(
            f"\nEvidence ID: {item['evidence_id']}"
            f"\nRetrieval score: {item['retrieval_score']}"
            f"\nRerank score: {item['rerank_score']}"
            f"\nText: {item['text'][:1200]}"
        )

    print("\n========== GENERATED ANSWER ==========")
    print(result["initial_response"])

    print("\n========== FINAL ANSWER ==========")
    print(result["final_response"])

    print("\n========== CLAIM VERIFICATION ==========")
    verification = result.get("final_verification", {})
    print(json.dumps(make_json_safe(verification), indent=2, ensure_ascii=False)[:12000])

    print("\n========== COUNTERFACTUAL ASSESSMENT ==========")
    print(json.dumps(
        make_json_safe(result.get("final_counterfactual", {})),
        indent=2,
        ensure_ascii=False,
        default=str,
    )[:6000])

    print("\n========== CHALLENGE ASSESSMENT ==========")
    print(json.dumps(
        make_json_safe(result.get("final_challenge", {})),
        indent=2,
        ensure_ascii=False,
        default=str,
    )[:6000])

    print("\n========== CONTROLLER DECISION ==========")
    print("Final action:", result.get("final_action"))
    print("Final decision:", json.dumps(
        make_json_safe(result.get("final_decision", {})),
        indent=2,
        ensure_ascii=False,
        default=str,
    ))
    print("Iterations:", result.get("iterations_completed"))
    print("Additional retrievals:", result.get("retrieval_attempts"))
    print("Regenerations:", result.get("regeneration_attempts"))

    print("\nElapsed seconds:", round(time.time() - start, 2))

    output_path = Path("outputs/integration_test_result.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(make_json_safe(result), file, indent=2, ensure_ascii=False)

    print("Saved result:", output_path)
    print("\n[COMPLETED] Real question-to-answer pipeline executed.")


if __name__ == "__main__":
    main()
