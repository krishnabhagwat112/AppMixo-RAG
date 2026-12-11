
import json
import logging
import time
from pathlib import Path
from urllib.parse import urlsplit

from app.config import BASE_DIR, TOP_K
from app.retriever import hybrid_search
from app.generator import generate_answer


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

QUESTIONS_FILE = BASE_DIR / "data" / "questions.json"
REPORT_FILE = BASE_DIR / "data" / "evaluation_results.json"


def normalize_path(url: str) -> str:
    """Normalize paths for source comparison."""
    return urlsplit(url).path.rstrip("/")


def safe_divide(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def evaluate():

    questions = json.loads(
        QUESTIONS_FILE.read_text(encoding="utf-8-sig")
    )

    if not questions:
        raise ValueError("Evaluation dataset is empty.")

    results = []

    for item in questions:

        started = time.perf_counter()

        result = {
            "id": item["id"],
            "question": item["question"],
            "expected_path": item["expected_path"],
            "expected_refusal": item["expected_refusal"],
            "retrieval_rank": None,
            "actual_refusal": None,
            "citation_match": None,
            "answer": None,
            "sources": [],
            "error": None,
        }

        logger.info(
            "Evaluating %s: %s",
            item["id"],
            item["question"],
        )

        try:

            chunks = hybrid_search(
                item["question"],
                top_k=max(TOP_K, 5),
            )

            expected_path = item["expected_path"]

            if expected_path:

                expected = normalize_path(expected_path)

                for rank, chunk in enumerate(chunks, start=1):

                    actual = normalize_path(
                        chunk["metadata"]["url"]
                    )

                    if actual == expected:
                        result["retrieval_rank"] = rank
                        break

            answer = generate_answer(
                question=item["question"],
                chunks=chunks[:TOP_K],
            )

            result["actual_refusal"] = answer.refused
            result["answer"] = answer.answer

            result["sources"] = [
                source.model_dump()
                for source in answer.sources
            ]

            if expected_path:

                result["citation_match"] = any(
                    normalize_path(source.url)
                    == normalize_path(expected_path)
                    for source in answer.sources
                )

        except Exception as exc:

            logger.exception(
                "Evaluation failed for %s",
                item["id"],
            )

            result["error"] = str(exc)

        result["latency_seconds"] = round(
            time.perf_counter() - started,
            3,
        )

        results.append(result)

    in_scope = [
        r for r in results
        if not r["expected_refusal"]
    ]

    out_of_scope = [
        r for r in results
        if r["expected_refusal"]
    ]

    successful = [
        r for r in results
        if r["error"] is None
    ]

    metrics = {
        "total_questions": len(results),

        "in_scope_questions": len(in_scope),

        "out_of_scope_questions": len(out_of_scope),

        "execution_errors": sum(
            r["error"] is not None
            for r in results
        ),

        "hit_at_1": safe_divide(
            sum(
                r["retrieval_rank"] == 1
                for r in in_scope
            ),
            len(in_scope),
        ),

        "hit_at_3": safe_divide(
            sum(
                r["retrieval_rank"] is not None
                and r["retrieval_rank"] <= 3
                for r in in_scope
            ),
            len(in_scope),
        ),

        "hit_at_5": safe_divide(
            sum(
                r["retrieval_rank"] is not None
                and r["retrieval_rank"] <= 5
                for r in in_scope
            ),
            len(in_scope),
        ),

        "mrr_at_5": safe_divide(
            sum(
                1 / r["retrieval_rank"]
                if r["retrieval_rank"]
                and r["retrieval_rank"] <= 5
                else 0
                for r in in_scope
            ),
            len(in_scope),
        ),

        "out_of_scope_refusal_accuracy": safe_divide(
            sum(
                r["actual_refusal"] is True
                for r in out_of_scope
            ),
            len(out_of_scope),
        ),

        "false_refusal_rate": safe_divide(
            sum(
                r["actual_refusal"] is True
                for r in in_scope
            ),
            len(in_scope),
        ),

        "citation_match_rate": safe_divide(
            sum(
                r["citation_match"] is True
                for r in in_scope
            ),
            len(in_scope),
        ),

        "average_latency_seconds": safe_divide(
            sum(
                r["latency_seconds"]
                for r in successful
            ),
            len(successful),
        ),
    }

    failures = [
        r for r in results
        if r["error"] is not None
        or r["actual_refusal"] != r["expected_refusal"]
        or (
            not r["expected_refusal"]
            and (
                r["retrieval_rank"] is None
                or r["retrieval_rank"] > 5
                or not r["citation_match"]
            )
        )
    ]

    report = {
        "metrics": metrics,
        "failures": failures,
        "results": results,
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("RAG EVALUATION RESULTS")
    print("=" * 60)

    print(json.dumps(metrics, indent=2))

    print(f"\nFailures: {len(failures)}")
    print(f"Report saved to: {REPORT_FILE}")


if __name__ == "__main__":
    evaluate()
