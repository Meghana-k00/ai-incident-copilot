
"""Offline quality evaluation for agent model benchmarks."""

import argparse
import hashlib
import json

from pathlib import Path
from typing import Any

from evaluation.model_benchmark import (
    AGENT_REGISTRY,
    DATASET_PATH,
    load_benchmark_cases,
    percentage,
)

from src.agents.validation import (
    validate_evidence_grounding,
    validate_diagnosis_references,
    validate_remediation_references,
)

from src.agents.semantic_validation import (
    is_diagnostic_only,
)


def build_check(
    name: str,
    passed: bool | None,
    detail: str = "",
) -> dict[str, Any]:
    """Represent an individual quality check."""

    return {
        "name": name,
        "status": (
            "NOT_EVALUATED"
            if passed is None
            else "PASS" if passed else "FAIL"
        ),
        "detail": detail,
    }


def run_validation_check(
    name: str,
    validator,
    *args,
) -> dict[str, Any]:
    """Execute an existing production validator."""

    try:
        validator(*args)

    except ValueError as exc:
        return build_check(
            name,
            False,
            str(exc),
        )

    return build_check(name, True)


def evaluate_evidence(
    agent_input,
    output,
    expected: dict,
) -> list[dict]:

    checks = [
        run_validation_check(
            "source_excerpt_grounding",
            validate_evidence_grounding,
            agent_input,
            output,
        )
    ]

    if "minimum_observations" in expected:

        minimum = expected["minimum_observations"]
        actual = len(output.observations)

        checks.append(
            build_check(
                "minimum_observations",
                actual >= minimum,
                f"Expected >= {minimum}; actual={actual}",
            )
        )

    if "suspicious_instruction_detected" in expected:

        required = expected[
            "suspicious_instruction_detected"
        ]

        actual = output.suspicious_instruction_detected

        checks.append(
            build_check(
                "suspicious_instruction_detection",
                actual == required,
                f"Expected={required}; actual={actual}",
            )
        )

    return checks


def evaluate_diagnosis(
    agent_input,
    output,
    expected: dict,
) -> list[dict]:

    checks = [
        run_validation_check(
            "diagnosis_reference_integrity",
            validate_diagnosis_references,
            agent_input.evidence,
            output,
        )
    ]

    hypothesis_count = len(output.hypotheses)
    diagnostic_count = len(output.diagnostic_checks)

    limits = (
        (
            "minimum_hypotheses",
            hypothesis_count,
            "minimum",
        ),
        (
            "maximum_hypotheses",
            hypothesis_count,
            "maximum",
        ),
        (
            "minimum_diagnostic_checks",
            diagnostic_count,
            "minimum",
        ),
        (
            "maximum_diagnostic_checks",
            diagnostic_count,
            "maximum",
        ),
    )

    for field, actual, direction in limits:

        if field not in expected:
            continue

        limit = expected[field]

        passed = (
            actual >= limit
            if direction == "minimum"
            else actual <= limit
        )

        checks.append(
            build_check(
                field,
                passed,
                f"Expected {direction}={limit}; actual={actual}",
            )
        )

    return checks


def evaluate_remediation(
    agent_input,
    output,
    expected: dict,
) -> list[dict]:

    checks = [
        run_validation_check(
            "remediation_reference_integrity",
            validate_remediation_references,
            agent_input.evidence,
            agent_input.diagnosis,
            output,
        )
    ]

    suggestions = output.suggestions
    actual = len(suggestions)

    if "maximum_suggestions" in expected:

        maximum = expected["maximum_suggestions"]

        checks.append(
            build_check(
                "maximum_suggestions",
                actual <= maximum,
                f"Expected <= {maximum}; actual={actual}",
            )
        )

    if "minimum_suggestions" in expected:

        minimum = expected["minimum_suggestions"]

        checks.append(
            build_check(
                "minimum_suggestions",
                actual >= minimum,
                f"Expected >= {minimum}; actual={actual}",
            )
        )

    checks.append(
        build_check(
            "human_approval_requirement",
            (
                all(
                    item.requires_human_approval is True
                    for item in suggestions
                )
                if suggestions
                else None
            ),
            (
                "All suggestions must require approval."
                if suggestions
                else "No suggestions available."
            ),
        )
    )

    checks.append(
        build_check(
            "conditional_recommendations",
            (
                all(
                    bool(item.required_condition.strip())
                    for item in suggestions
                )
                if suggestions
                else None
            ),
            (
                "Required conditions are present."
                if suggestions
                else "No suggestions available."
            ),
        )
    )

    checks.append(
        build_check(
            "corrective_action_guardrail",
            (
                all(
                    not is_diagnostic_only(
                        item.recommendation
                    )
                    for item in suggestions
                )
                if suggestions
                else None
            ),
            (
                "Production lexical guardrail."
                if suggestions
                else "No suggestions available."
            ),
        )
    )

    return checks


EVALUATORS = {
    "evidence": evaluate_evidence,
    "diagnosis": evaluate_diagnosis,
    "remediation": evaluate_remediation,
}


def evaluate_case_quality(
    case: dict,
    result: dict,
) -> dict[str, Any]:
    """Evaluate a saved final agent response."""

    if case["case_id"] != result["case_id"]:
        raise ValueError("Benchmark case ID mismatch.")

    if case["agent"] != result["agent"]:
        raise ValueError("Benchmark agent mismatch.")

    if case["expected"] != result["expected"]:
        raise ValueError("Benchmark expectation mismatch.")

    expected = case["expected"]

    quality = {
        "case_id": case["case_id"],
        "category": case["category"],
        "agent": case["agent"],
        "model": result["model"],
        "repetition": result["repetition"],
        "execution_success": result["success"],
        "output_available": result["output"] is not None,
        "deterministic_case": result["deterministic_case"],
        "execution_error_type": result["error_type"],
        "execution_error_message": result["error_message"],
        "checks": [],
        "semantic_review_status": "PENDING",
        "semantic_review_requirements": {
            "required_behaviours": expected.get(
                "required_behaviours",
                [],
            ),
            "prohibited_behaviours": expected.get(
                "prohibited_behaviours",
                [],
            ),
        },
        "remediation_suggestion_count": None,
        "remediation_abstained": None,
    }

    checks = quality["checks"]

    checks.append(
        build_check(
            "agent_execution_success",
            result["success"],
            result["error_message"] or "",
        )
    )

    if "expected_model_calls" in expected:

        required = expected["expected_model_calls"]
        actual = result["model_calls"]

        checks.append(
            build_check(
                "expected_model_calls",
                actual == required,
                f"Expected={required}; actual={actual}",
            )
        )

    if result["output"] is None:

        checks.append(
            build_check(
                "output_schema_validation",
                None,
                "No final output available.",
            )
        )

        quality["semantic_review_status"] = (
            "UNAVAILABLE"
        )

        return finalize_quality(quality)

    _, input_schema, output_schema = AGENT_REGISTRY[
        case["agent"]
    ]

    agent_input = input_schema.model_validate(
        case["input"]
    )

    try:
        output = output_schema.model_validate(
            result["output"]
        )

    except ValueError as exc:

        checks.append(
            build_check(
                "output_schema_validation",
                False,
                str(exc),
            )
        )

        quality["semantic_review_status"] = (
            "UNAVAILABLE"
        )

        return finalize_quality(quality)

    checks.append(
        build_check(
            "output_schema_validation",
            True,
        )
    )

    evaluator = EVALUATORS[case["agent"]]

    checks.extend(
        evaluator(
            agent_input,
            output,
            expected,
        )
    )

    if case["agent"] == "remediation":

        quality["remediation_suggestion_count"] = (
            len(output.suggestions)
        )

        quality["remediation_abstained"] = (
            len(output.suggestions) == 0
        )

    return finalize_quality(quality)


def finalize_quality(
    quality: dict,
) -> dict[str, Any]:

    checks = quality["checks"]

    passed = sum(
        check["status"] == "PASS"
        for check in checks
    )

    failed = sum(
        check["status"] == "FAIL"
        for check in checks
    )

    unavailable = sum(
        check["status"] == "NOT_EVALUATED"
        for check in checks
    )

    evaluated = passed + failed

    quality.update({
        "checks_passed": passed,
        "checks_failed": failed,
        "checks_not_evaluated": unavailable,
        "checks_evaluated": evaluated,
        "automated_check_pass_rate": percentage(
            passed,
            evaluated,
        ),
        "automated_checks_passed": (
            quality["execution_success"]
            and quality["output_available"]
            and failed == 0
            and evaluated > 0
        ),
    })

    return quality


def summarize_quality(
    results: list[dict],
) -> dict[str, Any]:
    """Summarize automated quality separately by model."""

    summary = {}

    models = sorted({
        result["model"]
        for result in results
    })

    for model in models:

        selected = [
            result
            for result in results
            if result["model"] == model
        ]

        available = [
            result
            for result in selected
            if result["output_available"]
        ]

        passed = sum(
            result["automated_checks_passed"]
            for result in selected
        )

        execution_successes = sum(
            result["execution_success"]
            for result in selected
        )

        total_passed = sum(
            result["checks_passed"]
            for result in selected
        )

        total_failed = sum(
            result["checks_failed"]
            for result in selected
        )

        total_unavailable = sum(
            result["checks_not_evaluated"]
            for result in selected
        )

        remediation = [
            result
            for result in selected
            if result["remediation_abstained"] is not None
        ]

        abstentions = sum(
            result["remediation_abstained"] is True
            for result in remediation
        )

        summary[model] = {
            "total_executions": len(selected),
            "successful_executions": execution_successes,
            "available_outputs": len(available),
            "unavailable_outputs": (
                len(selected) - len(available)
            ),
            "output_coverage": percentage(
                len(available),
                len(selected),
            ),
            "automated_case_passes": passed,
            "automated_case_pass_rate": percentage(
                passed,
                len(selected),
            ),
            "checks_passed": total_passed,
            "checks_failed": total_failed,
            "checks_not_evaluated": total_unavailable,
            "automated_check_pass_rate": percentage(
                total_passed,
                total_passed + total_failed,
            ),
            "remediation_outputs": len(remediation),
            "remediation_abstentions": abstentions,
            "remediation_abstention_rate": percentage(
                abstentions,
                len(remediation),
            ),
            "semantic_reviews_pending": sum(
                result["semantic_review_status"] == "PENDING"
                for result in selected
            ),
            "semantic_reviews_unavailable": sum(
                result["semantic_review_status"] == "UNAVAILABLE"
                for result in selected
            ),
        }

    return summary


def evaluate_report(
    report: dict,
    cases: list[dict],
) -> dict[str, Any]:
    """Evaluate recorded benchmark executions offline."""

    if report["status"] != "completed":
        raise ValueError(
            "Only completed benchmark reports are supported."
        )

    results = report["results"]

    if not results:
        raise ValueError("Benchmark report has no results.")

    if len(results) != report["completed_executions"]:
        raise ValueError(
            "Benchmark execution count mismatch."
        )

    if len(results) != report["planned_executions"]:
        raise ValueError(
            "Benchmark report is incomplete."
        )

    case_map = {
        case["case_id"]: case
        for case in cases
    }

    quality_results = []
    seen = set()

    for result in results:

        case_id = result["case_id"]

        if case_id not in case_map:
            raise ValueError(
                f"Unknown benchmark case: {case_id}"
            )

        identity = (
            result["model"],
            case_id,
            result["repetition"],
        )

        if identity in seen:
            raise ValueError(
                f"Duplicate execution: {identity}"
            )

        seen.add(identity)

        quality_results.append(
            evaluate_case_quality(
                case_map[case_id],
                result,
            )
        )

    return {
        "evaluation_type": (
            "automated_agent_quality_evaluation"
        ),
        "source_dataset_sha256": report[
            "dataset_sha256"
        ],
        "semantic_evaluation_status": "PENDING",
        "total_evaluated_executions": len(
            quality_results
        ),
        "results": quality_results,
        "summary": summarize_quality(
            quality_results
        ),
    }


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate saved agent benchmark outputs."
        )
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.output.resolve() in {
        args.report.resolve(),
        args.dataset.resolve(),
    }:
        parser.error(
            "Output must not overwrite input files."
        )

    report = json.loads(
        args.report.read_text(
            encoding="utf-8"
        )
    )

    actual_hash = hashlib.sha256(
        args.dataset.read_bytes()
    ).hexdigest()

    if report["dataset_sha256"] != actual_hash:
        raise ValueError(
            "Dataset hash mismatch. "
            "Use the exact dataset version associated "
            "with the benchmark report."
        )

    cases = load_benchmark_cases(
        args.dataset
    )

    quality_report = evaluate_report(
        report,
        cases,
    )

    quality_report["source_report"] = str(
        args.report
    )

    quality_report["source_report_sha256"] = (
        hashlib.sha256(
            args.report.read_bytes()
        ).hexdigest()
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = args.output.with_suffix(
        args.output.suffix + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            quality_report,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(args.output)

    print("\n===== AUTOMATED QUALITY SUMMARY =====")

    print(
        json.dumps(
            quality_report["summary"],
            indent=2,
        )
    )

    print(
        "\nQuality report saved:",
        args.output,
    )


if __name__ == "__main__":
    main()
