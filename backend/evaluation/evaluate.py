import csv
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from backend.app.agentic_rag import agentic_rag
from backend.app.rag import ordinary_rag
from backend.app.schemas import BenchmarkQuestionResult, BenchmarkSummary

QUESTIONS_PATH = Path(__file__).with_name("questions.json")
RESULTS_CSV_PATH = Path(__file__).with_name("results.csv")
RESULTS_JSON_PATH = Path(__file__).with_name("results.json")


def normalize(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(cleaned.split())


def check_answer_correct(answer: str, expected: str, category: str) -> bool:
    norm_ans = normalize(answer)
    norm_exp = normalize(expected)

    if category == "insufficient_evidence":
        # Check if the model correctly identified lack of evidence
        refusal_phrases = [
            "do not contain",
            "not provide enough",
            "not contain enough",
            "no information",
            "insufficient",
            "unavailable",
        ]
        return any(phrase in norm_ans for phrase in refusal_phrases)

    # For factual and multi-step, check if the expected key terms are contained
    key_terms = [t for t in norm_exp.split() if len(t) > 2 and t not in {"the", "was", "and", "which", "what"}]
    if not key_terms:
        return norm_exp in norm_ans
    # If all or majority of specific key terms are present
    match_count = sum(1 for term in key_terms if term in norm_ans)
    return match_count >= max(1, len(key_terms) * 0.7)


def run_full_benchmark() -> BenchmarkSummary:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    results: list[BenchmarkQuestionResult] = []
    csv_rows = []

    print(f"\n=======================================================")
    print(f"Starting Evaluation Benchmark ({len(questions)} Questions)")
    print(f"Comparing Conventional Baseline RAG vs Adaptive Agentic RAG")
    print(f"=======================================================\n")

    for item in questions:
        q_id = item["id"]
        category = item["category"]
        question = item["question"]
        expected = item["expected"]

        print(f"[{q_id}/{len(questions)}] ({category}) {question}")

        ordinary = ordinary_rag(question)
        agentic = agentic_rag(question)

        ord_correct = check_answer_correct(ordinary.answer, expected, category)
        agt_correct = check_answer_correct(agentic.answer, expected, category)

        ord_status = "PASS" if ord_correct else "FAIL"
        agt_status = "PASS" if agt_correct else "FAIL"
        print(f"  -> Ordinary: [{ord_status}] ({ordinary.latency_ms} ms)")
        print(f"  -> Agentic:  [{agt_status}] ({agentic.latency_ms} ms, {agentic.retrieval_rounds} rounds, verified={agentic.verified})")

        res_obj = BenchmarkQuestionResult(
            id=q_id,
            category=category,
            question=question,
            expected=expected,
            ordinary_answer=ordinary.answer,
            agentic_answer=agentic.answer,
            ordinary_correct=ord_correct,
            agentic_correct=agt_correct,
            ordinary_latency_ms=ordinary.latency_ms,
            agentic_latency_ms=agentic.latency_ms,
            ordinary_rounds=ordinary.retrieval_rounds,
            agentic_rounds=agentic.retrieval_rounds,
            agentic_verified=agentic.verified,
        )
        results.append(res_obj)

        csv_rows.append(
            {
                "id": q_id,
                "category": category,
                "question": question,
                "expected": expected,
                "ordinary_correct": ord_correct,
                "agentic_correct": agt_correct,
                "ordinary_latency_ms": ordinary.latency_ms,
                "agentic_latency_ms": agentic.latency_ms,
                "ordinary_rounds": ordinary.retrieval_rounds,
                "agentic_rounds": agentic.retrieval_rounds,
                "agentic_verified": agentic.verified,
                "ordinary_answer": ordinary.answer.replace("\n", " "),
                "agentic_answer": agentic.answer.replace("\n", " "),
            }
        )

    # Save CSV
    if csv_rows:
        fieldnames = list(csv_rows[0].keys())
        with RESULTS_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    total = len(results)
    ord_acc = sum(1 for r in results if r.ordinary_correct) / total if total else 0.0
    agt_acc = sum(1 for r in results if r.agentic_correct) / total if total else 0.0
    ord_avg_lat = sum(r.ordinary_latency_ms for r in results) / total if total else 0.0
    agt_avg_lat = sum(r.agentic_latency_ms for r in results) / total if total else 0.0
    ord_avg_rnd = sum(r.ordinary_rounds for r in results) / total if total else 1.0
    agt_avg_rnd = sum(r.agentic_rounds for r in results) / total if total else 1.0

    summary = BenchmarkSummary(
        total_questions=total,
        ordinary_accuracy=round(ord_acc, 3),
        agentic_accuracy=round(agt_acc, 3),
        ordinary_avg_latency_ms=round(ord_avg_lat, 1),
        agentic_avg_latency_ms=round(agt_avg_lat, 1),
        ordinary_avg_rounds=round(ord_avg_rnd, 2),
        agentic_avg_rounds=round(agt_avg_rnd, 2),
        results=results,
    )

    # Save JSON for frontend
    RESULTS_JSON_PATH.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    print("\n=======================================================")
    print("Benchmark Completed Successfully!")
    print(f"Total Questions Evaluated: {total}")
    print(f"Ordinary Baseline Accuracy: {ord_acc:.1%}")
    print(f"Adaptive Agentic Accuracy:  {agt_acc:.1%}")
    print(f"Accuracy Delta:             {(agt_acc - ord_acc):+.1%}")
    print(f"Ordinary Avg Latency:       {ord_avg_lat:.0f} ms")
    print(f"Agentic Avg Latency:        {agt_avg_lat:.0f} ms")
    print(f"Saved CSV to: {RESULTS_CSV_PATH}")
    print(f"Saved JSON to: {RESULTS_JSON_PATH}")
    print("=======================================================\n")

    return summary


def main():
    run_full_benchmark()


if __name__ == "__main__":
    main()
