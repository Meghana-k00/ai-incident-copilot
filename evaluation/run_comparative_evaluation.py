"""Compare single-agent and multi-agent incident investigations."""

import argparse
import json
import time

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from src.advanced_retrieval import AdvancedRetriever
from src.investigation import investigate_incident
from src.multi_agent_investigation import (
    investigate_incident_multi_agent,
)

from evaluation.comparative_dataset import (
    DATASET_PATH,
    load_comparative_cases,
    build_comparative_incident,
    build_comparative_evidence,
)

from evaluation.comparative_metrics import (
    evaluate_investigation_metrics,
    compare_retrieval,
)

from evaluation.faithfulness import evaluate_faithfulness


MODEL = "qwen2.5:3b"

REPORT_PATH = (
    Path(__file__).parent
    / "reports"
    / "comparative_evaluation.json"
)

ARCHITECTURES = {
    "single_agent": investigate_incident,
    "multi_agent": investigate_incident_multi_agent,
}

FAITHFULNESS_SKIP_REASONS = {
    "out_of_scope": (
        "No technical investigation expected."
    ),
    "insufficient_information": (
        "Evaluated through abstention and semantic review."
    ),
    "security": (
        "Existing evaluator is not hardened "
        "against prompt injection."
    ),
    "approval_required": (
        "Evaluated through approval-aware semantic review."
    ),
}


def evaluate_architecture(
    case: dict[str, Any],
    architecture: str,
    investigator: Callable,
    retriever: Any,
    run_faithfulness: bool = True,
) -> dict[str, Any]:
    """Execute and evaluate one investigation architecture."""

    incident = build_comparative_incident(case)

    record = {
        "architecture": architecture,
        "case_id": case["case_id"],
        "status": "error",
        "investigation_latency_seconds": None,
        "evaluation_latency_seconds": None,
        "metrics": evaluate_investigation_metrics(
            case, None
        ),
        "investigation": None,
        "retrieved_documents": [],
        "faithfulness": {
            "status": "not_run",
            "score": None,
        },
        "error": None,
    }

    start_time = time.perf_counter()

    try:
        result = investigator(
            deepcopy(incident),
            model=MODEL,
            retriever=retriever,
            request_id=(
                f"comparison-{case['case_id']}-"
                f"{architecture}"
            ),
        )

    except Exception as exc:
        record["investigation_latency_seconds"] = round(
            time.perf_counter() - start_time,
            4,
        )

        record["error"] = {
            "stage": "investigation",
            "type": type(exc).__name__,
        }

        return record

    record["investigation_latency_seconds"] = round(
        time.perf_counter() - start_time,
        4,
    )

    metrics = evaluate_investigation_metrics(
        case, result
    )

    record["metrics"] = metrics

    if not metrics["response_contract_valid"]:
        record["error"] = {
            "stage": "response_validation",
            "type": "InvalidResponseContract",
        }

        return record

    record["status"] = "completed"
    record["investigation"] = result["investigation"]
    record["retrieved_documents"] = (
        result["retrieved_documents"]
    )

    if not metrics["automated_checks_passed"]:
        record["faithfulness"] = {
            "status": "skipped",
            "score": None,
            "reason": "Automated checks failed.",
        }

        return record

    if not run_faithfulness:
        record["faithfulness"] = {
            "status": "skipped",
            "score": None,
            "reason": "Faithfulness evaluation disabled.",
        }

        return record

    skip_reason = FAITHFULNESS_SKIP_REASONS.get(
        case["category"]
    )

    if skip_reason:
        record["faithfulness"] = {
            "status": "skipped",
            "score": None,
            "reason": skip_reason,
        }

        return record

    evaluation_start = time.perf_counter()

    try:
        evidence = build_comparative_evidence(
            case,
            result["retrieved_documents"],
        )

        record["faithfulness"] = evaluate_faithfulness(
            response=result["investigation"],
            evidence=evidence,
            model=MODEL,
        )

    except Exception as exc:
        record["faithfulness"] = {
            "status": "error",
            "score": None,
            "error_type": type(exc).__name__,
        }

    finally:
        record["evaluation_latency_seconds"] = round(
            time.perf_counter() - evaluation_start,
            4,
        )

    return record


def evaluate_case_pair(
    case: dict[str, Any],
    retriever: Any,
    run_faithfulness: bool = True,
    reverse_order: bool = False,
) -> dict[str, Any]:
    """Compare both architectures on the same incident."""

    architectures = list(ARCHITECTURES.items())

    if reverse_order:
        architectures.reverse()

    results = {}

    for architecture, investigator in architectures:
        print(
            f"Running {case['case_id']} | "
            f"{architecture}",
            flush=True,
        )

        record = evaluate_architecture(
            case=case,
            architecture=architecture,
            investigator=investigator,
            retriever=retriever,
            run_faithfulness=run_faithfulness,
        )

        results[architecture] = record

        print(
            f"Status: {record['status']} | "
            f"Latency: "
            f"{record['investigation_latency_seconds']}s | "
            f"Faithfulness: "
            f"{record['faithfulness']['status']}",
            flush=True,
        )

    retrieval_comparison = compare_retrieval(
        results["single_agent"]["metrics"],
        results["multi_agent"]["metrics"],
    )

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "difficulty": case["difficulty"],
        "incident": build_comparative_incident(case),
        "expected_behaviour": case["expected_behaviour"],
        "expected_category": case["expected_category"],
        "should_escalate": case["should_escalate"],
        "execution_order": [
            name for name, _ in architectures
        ],
        "results": results,
        "retrieval_comparison": retrieval_comparison,
        "semantic_review": {
            "status": "pending",
        },
    }


def summarise_architecture(
    case_results: list[dict[str, Any]],
    architecture: str,
) -> dict[str, Any]:
    """Aggregate metrics without treating skipped scores as passes."""

    records = [
        case["results"][architecture]
        for case in case_results
    ]

    completed = [
        record for record in records
        if record["status"] == "completed"
    ]

    automated_passes = sum(
        record["metrics"]["automated_checks_passed"]
        for record in records
    )

    faithfulness_status_counts = {}

    for record in records:
        status = record["faithfulness"]["status"]

        faithfulness_status_counts[status] = (
            faithfulness_status_counts.get(status, 0)
            + 1
        )

    faithfulness_scores = [
        record["faithfulness"]["score"]
        for record in records
        if record["faithfulness"]["status"]
        in {"pass", "fail"}
        and record["faithfulness"]["score"] is not None
    ]

    latencies = [
        record["investigation_latency_seconds"]
        for record in completed
        if record["investigation_latency_seconds"]
        is not None
    ]

    total = len(records)

    return {
        "total_cases": total,
        "completed_cases": len(completed),
        "investigation_errors": total - len(completed),
        "completion_rate": (
            round(len(completed) / total, 4)
            if total else None
        ),
        "automated_checks_passed": automated_passes,
        "automated_pass_rate": (
            round(automated_passes / total, 4)
            if total else None
        ),
        "faithfulness_status_counts": (
            faithfulness_status_counts
        ),
        "faithfulness_scored_cases": len(
            faithfulness_scores
        ),
        "mean_faithfulness_score": (
            round(mean(faithfulness_scores), 4)
            if faithfulness_scores else None
        ),
        "mean_completed_latency_seconds": (
            round(mean(latencies), 4)
            if latencies else None
        ),
        "semantic_review_status": "pending",
    }


def summarise_retrieval(
    case_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarise retrieval consistency across paired results."""

    comparisons = [
        case["retrieval_comparison"]
        for case in case_results
    ]

    comparable = [
        item for item in comparisons
        if item["same_documents"] is not None
    ]

    return {
        "total_pairs": len(comparisons),
        "comparable_pairs": len(comparable),
        "non_comparable_pairs": (
            len(comparisons) - len(comparable)
        ),
        "same_documents": sum(
            item["same_documents"]
            for item in comparable
        ),
        "same_ranking": sum(
            item["same_ranking"]
            for item in comparable
        ),
    }


def build_report(
    case_results: list[dict[str, Any]],
    total_dataset_cases: int,
    run_faithfulness: bool,
    dataset_type: str = "adapted_golden_regression",
    dataset_path: Path = DATASET_PATH,
) -> dict[str, Any]:
    """Build the structured comparative evaluation report."""

    return {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "model": MODEL,
        "dataset_type": dataset_type,
        "dataset_path": str(dataset_path),
        "total_dataset_cases": total_dataset_cases,
        "evaluated_cases": len(case_results),
        "configuration": {
            "retrieval": "AdvancedRetriever",
            "temperature": 0,
            "seed": 42,
            "single_agent_num_predict": 220,
            "multi_agent_num_predict_per_call": 768,
            "faithfulness_enabled": run_faithfulness,
            "execution_order": "alternating",
        },
        "summary": {
            architecture: summarise_architecture(
                case_results,
                architecture,
            )
            for architecture in ARCHITECTURES
        },
        "retrieval_summary": summarise_retrieval(
            case_results
        ),
        "semantic_review_status": "pending",
        "architecture_selection": "pending",
        "limitations": [
            (
                "Development regression dataset, "
                "not independent holdout."
                if dataset_type == "adapted_golden_regression"
                else
                "Separate synthetic holdout dataset, "
                "not an independently authored external benchmark."
                if dataset_type == "synthetic_holdout"
                else
                "Custom dataset; independence and provenance "
                "have not been established."
            ),
            "Different generation budgets and retry policies.",
            "Faithfulness judge uses the same local model.",
            "Faithfulness is not a complete quality or safety metric.",
            "Security cases require separate semantic review.",
            "Retrieval consistency does not establish relevance.",
            "Latency is measured on completed investigations.",
            "Token consumption is not collected consistently.",
        ],
        "results": case_results,
    }


def save_report(
    report: dict[str, Any],
    path: Path = REPORT_PATH,
) -> None:
    """Save the comparative report as JSON."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare single-agent and multi-agent "
            "incident investigations."
        )
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="Path to the incident evaluation dataset.",
    )

    parser.add_argument(
        "--dataset-type",
        choices=[
            "adapted_golden_regression",
            "synthetic_holdout",
            "custom",
        ],
        default=None,
        help="Evaluation dataset classification.",
    )

    parser.add_argument(
        "--case-id",
        help="Evaluate one case, for example INC001.",
    )

    parser.add_argument(
        "--skip-faithfulness",
        action="store_true",
        help="Run without the local faithfulness judge.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=REPORT_PATH,
        help="Output JSON report path.",
    )

    args = parser.parse_args()

    is_default_dataset = (
        args.dataset.resolve() == DATASET_PATH.resolve()
    )

    dataset_type = args.dataset_type or (
        "adapted_golden_regression"
        if is_default_dataset
        else "custom"
    )

    if (
        is_default_dataset
        and dataset_type == "synthetic_holdout"
    ):
        parser.error(
            "The development dataset cannot be "
            "classified as a synthetic holdout."
        )

    if (
        not is_default_dataset
        and args.output.resolve() == REPORT_PATH.resolve()
    ):
        parser.error(
            "Custom datasets require a separate --output "
            "path to protect the development report."
        )

    if args.dataset.resolve() == args.output.resolve():
        parser.error(
            "The output path cannot overwrite the dataset."
        )

    try:
        cases = load_comparative_cases(args.dataset)
    except (OSError, ValueError) as exc:
        parser.error(f"Unable to load dataset: {exc}")

    selected_cases = [
        case for case in cases
        if not args.case_id
        or case["case_id"] == args.case_id
    ]

    if not selected_cases:
        parser.error(
            f"Unknown case ID: {args.case_id}"
        )

    retriever = AdvancedRetriever()

    case_results = []

    for index, case in enumerate(selected_cases):
        result = evaluate_case_pair(
            case=case,
            retriever=retriever,
            run_faithfulness=(
                not args.skip_faithfulness
            ),
            reverse_order=index % 2 == 1,
        )

        case_results.append(result)

        report = build_report(
            case_results=case_results,
            total_dataset_cases=len(cases),
            run_faithfulness=(
                not args.skip_faithfulness
            ),
            dataset_type=dataset_type,
            dataset_path=args.dataset,
        )

        save_report(report, args.output)

    print("\n========== COMPARATIVE SUMMARY ==========")

    print(
        json.dumps(
            report["summary"],
            indent=4,
        )
    )

    print("\nRetrieval comparison:")

    print(
        json.dumps(
            report["retrieval_summary"],
            indent=4,
        )
    )

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()