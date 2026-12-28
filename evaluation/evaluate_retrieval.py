
import json
import time
from pathlib import Path

from src.retrieval import IncidentRetriever
from src.hybrid_retrieval import HybridRetriever
from src.advanced_retrieval import AdvancedRetriever


DATASET_PATH = (
    Path(__file__).resolve().parent
    / "datasets"
    / "retrieval_holdout.json"
)


def evaluate_configuration(name, search, cases):
    recall_scores = []
    reciprocal_ranks = []

    total_matched = 0
    total_expected = 0
    total_retrieved = 0

    unsupported_count = 0
    rejected_count = 0

    latencies = []
    failures = []

    for case in cases:
        expected = set(case["expected_documents"])

        start = time.perf_counter()
        results = search(case["query"])
        latencies.append(time.perf_counter() - start)

        retrieved = list(dict.fromkeys(
            document["id"] for document in results
        ))

        matched = expected.intersection(retrieved)

        total_matched += len(matched)
        total_expected += len(expected)
        total_retrieved += len(retrieved)

        if expected:
            recall = len(matched) / len(expected)
            recall_scores.append(recall)

            reciprocal_rank = next(
                (
                    1 / rank
                    for rank, document_id in enumerate(
                        retrieved, start=1
                    )
                    if document_id in expected
                ),
                0.0,
            )

            reciprocal_ranks.append(reciprocal_rank)

            if matched != expected:
                failures.append({
                    "id": case["id"],
                    "type": "Missing relevant evidence",
                    "missing": sorted(expected - matched),
                    "retrieved": retrieved,
                })

        else:
            unsupported_count += 1

            if not retrieved:
                rejected_count += 1
            else:
                failures.append({
                    "id": case["id"],
                    "type": "Unsupported query accepted",
                    "retrieved": retrieved,
                })

    macro_recall = (
        sum(recall_scores) / len(recall_scores)
        if recall_scores else 0.0
    )

    micro_recall = (
        total_matched / total_expected
        if total_expected else 0.0
    )

    precision = (
        total_matched / total_retrieved
        if total_retrieved else 0.0
    )

    f1 = (
        2 * precision * micro_recall
        / (precision + micro_recall)
        if precision + micro_recall > 0
        else 0.0
    )

    mrr = (
        sum(reciprocal_ranks) / len(reciprocal_ranks)
        if reciprocal_ranks else 0.0
    )

    rejection_rate = (
        rejected_count / unsupported_count
        if unsupported_count else 0.0
    )

    return {
        "configuration": name,
        "macro_recall_at_3": macro_recall,
        "micro_recall": micro_recall,
        "micro_precision": precision,
        "micro_f1": f1,
        "mrr": mrr,
        "unsupported_rejection_rate": rejection_rate,
        "matched_documents": total_matched,
        "expected_documents": total_expected,
        "retrieved_documents": total_retrieved,
        "average_latency_ms": (
            sum(latencies) / len(latencies) * 1000
            if latencies else 0.0
        ),
        "failures": failures,
    }


def main():
    cases = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    semantic = IncidentRetriever()
    hybrid = HybridRetriever(semantic)
    advanced = AdvancedRetriever(semantic)

    configurations = [
        (
            "A - Original Semantic",
            lambda query: semantic.search(
                query,
                top_k=3,
                max_distance=0.25,
            ),
        ),
        (
            "B - Tuned Semantic",
            lambda query: semantic.search(
                query,
                top_k=3,
                max_distance=0.43,
            ),
        ),
        (
            "C - Hybrid Retrieval",
            lambda query: hybrid.search(
                query,
                top_k=3,
                candidate_k=6,
                max_distance=0.43,
            ),
        ),
        (
            "D - Advanced Retrieval",
            lambda query: advanced.search(
                query,
                top_k=3,
                candidate_k=6,
                max_distance=0.43,
                min_score_ratio=0.80,
            ),
        ),
    ]

    all_results = []

    for name, search in configurations:
        print(f"\nEvaluating: {name}", flush=True)

        result = evaluate_configuration(
            name,
            search,
            cases,
        )

        all_results.append(result)

        print(
            f"Macro Recall@3: "
            f"{result['macro_recall_at_3']:.2%}"
        )
        print(
            f"Micro Recall: "
            f"{result['micro_recall']:.2%}"
        )
        print(
            f"Micro Precision: "
            f"{result['micro_precision']:.2%}"
        )
        print(
            f"Micro F1: {result['micro_f1']:.2%}"
        )
        print(f"MRR: {result['mrr']:.4f}")
        print(
            f"Unsupported rejection: "
            f"{result['unsupported_rejection_rate']:.2%}"
        )
        print(
            f"Matched documents: "
            f"{result['matched_documents']}/"
            f"{result['expected_documents']}"
        )
        print(
            f"Total retrieved: "
            f"{result['retrieved_documents']}"
        )
        print(
            f"Average latency: "
            f"{result['average_latency_ms']:.2f} ms"
        )

        print("Failures:")

        if not result["failures"]:
            print("None")
        else:
            for failure in result["failures"]:
                print(failure)

    output_dir = (
        Path(__file__).resolve().parent / "results"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / "retrieval_comparison.json"
    )

    output_path.write_text(
        json.dumps(all_results, indent=2),
        encoding="utf-8",
    )

    print("\nEvaluation completed.")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
