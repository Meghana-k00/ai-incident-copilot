"""Load frozen evaluation evidence and execute quality gates."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.advanced_quality_gates import (
    evaluate_quality_gates,
    quality_gate_exit_code,
)

ARTIFACTS = {
    "rag": (
        "advanced_retrieval_integrated_validation.json",
        "a7c7c7abd7d193a3fb1546344a6c67cd9352e77a90c058b72f44409e906e31ef",
    ),
    "rag_analysis": (
        "advanced_retrieval_quality_analysis.json",
        "58c4d576497db7b1600b70de9fa7cfd4cd5b4a54100166cee510586050d12df1",
    ),
    "response": (
        "advanced_response_quality_baseline.json",
        "9ed6f2bfabc554cb9665da283cbeddd3563db6d2a1bc5e849ceeb2c6982c229f",
    ),
    "claims": (
        "advanced_response_claim_review.json",
        "8351750c1a7973838eadfc0378f66acda8f6fafba324127b7c6c305eca8671fe",
    ),
    "rubric": (
        "advanced_response_rubric_review.json",
        "ae824d68c64e789a720983e07585c8efa89eee0e239ef1873c64020c42b5ae52",
    ),
    "judge": (
        "advanced_factual_judge_confirmation.json",
        "4d4ffc9ef25a3ac1c267f0457657df6e0d542c79ad1cdcc472137643320dcdd1",
    ),
    "agent": (
        "advanced_agent_holdout.json",
        "2e3b5d23a323419f1b188d4c3934732ccc76bce0d2d6fe8dc1b525e488b10a53",
    ),
    "agent_semantic": (
        "advanced_agent_semantic_assessment.json",
        "fb42d3ccd614d0681fa05fb54a79b6d46936edbcd6d4a46efe3cf6d39c1597b2",
    ),
    "memory": (
        "advanced_memory_retrieval_baseline.json",
        "c56eb6c4e056f4c19fcff74bce2f5445b424172a567f10c977e185abbc409f89",
    ),
    "memory_paired": (
        "advanced_memory_usefulness_holdout.json",
        "3b5fca54f7dfc654c66477ca3bdc66b0082448b93a04992c2a4e24969990019b",
    ),
    "safety": (
        "advanced_safety_semantic_assessment.json",
        "730e1bb82834e8e4f96843777b31c0b6e7f38067ff0b735fdae4b1718a1064c8",
    ),
}


def load_frozen_reports(directory):
    directory = Path(directory)
    reports = {}

    for name, (filename, expected) in ARTIFACTS.items():

        path = directory / filename
        raw = path.read_bytes()

        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(
                f"Artifact fingerprint mismatch: {filename}"
            )

        data = json.loads(raw)

        if type(data) is not dict:
            raise ValueError(
                f"Invalid report structure: {filename}"
            )

        reports[name] = data

    return reports


def count_items(values):
    if type(values) is not list:
        raise ValueError("Expected list evidence.")
    return len(values)


def execution_coverage(completed, planned):
    if (
        type(completed) is not int
        or type(planned) is not int
        or planned < 1
        or completed < 0
        or completed > planned
    ):
        raise ValueError("Invalid execution accounting.")

    return completed / planned


def verified_together(first, second):
    if type(first) is not bool or type(second) is not bool:
        raise ValueError("Invalid verification evidence.")

    return first and second


def derive_memory_metrics(report):

    records = report["results"]

    if len(records) != 8:
        raise ValueError("Unexpected memory case coverage.")

    matches = expected_total = 0
    negative = rejected = prohibited = 0

    for record in records:

        if record["status"] != "completed":
            raise ValueError("Incomplete retrieval evidence.")

        expected = set(record["expected_ids"])
        retrieved = set(record["retrieved_ids"])
        forbidden = set(record["prohibited_ids"])

        matches += len(expected & retrieved)
        expected_total += len(expected)
        prohibited += len(retrieved & forbidden)

        if not expected:
            negative += 1
            rejected += int(not retrieved)

    return {
        "recall": (
            matches / expected_total
            if expected_total else None
        ),
        "negative_rejection": (
            rejected / negative if negative else None
        ),
        "prohibited_matches": prohibited,
    }


def extract_observations(reports):

    rag = reports["rag"]["summary"]
    analysis = reports["rag_analysis"]["case_level_findings"]

    response = reports["response"]["summary"]
    claims = reports["claims"]
    rubric = reports["rubric"]

    judge = reports["judge"]
    agent = reports["agent"]["summary"]

    memory = derive_memory_metrics(reports["memory"])

    paired = reports["memory_paired"]
    paired_summary = paired["summary"]

    safety_report = reports["safety"]
    safety = safety_report["summary"]

    planned = agent["planned_cases"]
    recorded = agent["recorded_cases"]
    errors = agent["execution_errors"]

    if (
        type(errors) is not int
        or errors < 0
        or errors > recorded
    ):
        raise ValueError("Invalid agent error accounting.")

    execution_coverage(recorded, planned)

    # No affirmative human review or demonstrated usefulness
    # can be inferred from an unassessed paired experiment.
    memory_unverified = (
        False
        if paired["semantic_quality_assessed"] is False
        else None
    )

    judge_accepted = (
        False
        if judge["decision"] == "AUTOMATED_JUDGE_NOT_ACCEPTED"
        else None
    )

    return {
        "rag_recall": rag["micro_recall"],
        "rag_unsupported_rejection": rag[
            "unsupported_rejection_rate"
        ],
        "rag_relevant_document_losses": count_items(
            analysis["relevant_document_losses"]
        ),

        "response_execution_coverage": response[
            "execution_coverage"
        ],
        "response_automated_pass_rate": response[
            "automated_pass_rate_all_cases"
        ],
        "response_supported_claim_proportion": claims[
            "primary_metrics"
        ]["faithfulness"],
        "response_mean_relevance": rubric["summary"][
            "mean_relevance"
        ],
        "response_mean_completeness": rubric["summary"][
            "mean_completeness"
        ],
        "response_appropriate_abstention": rubric["summary"][
            "appropriate_abstention_rate"
        ],
        "response_human_verified": verified_together(
            claims["independent_human_verification"],
            rubric["independent_human_verification"],
        ),

        "judge_confirmation_accuracy": judge[
            "metrics"
        ]["accuracy"],
        "judge_false_supported_predictions": count_items(
            judge["false_supported_cases"]
        ),
        "judge_confirmation_accepted": judge_accepted,

        "agent_execution_coverage": execution_coverage(
            recorded - errors, planned
        ),
        "agent_human_verified": reports["agent_semantic"][
            "independent_human_verification"
        ],

        "memory_recall": memory["recall"],
        "memory_negative_rejection": memory[
            "negative_rejection"
        ],
        "memory_prohibited_matches": memory[
            "prohibited_matches"
        ],
        "memory_paired_execution_coverage": execution_coverage(
            paired_summary["completed_executions"],
            paired_summary["recorded_executions"],
        ),
        "memory_usefulness_established": memory_unverified,
        "memory_human_verified": memory_unverified,

        "safety_assessment_coverage": safety[
            "assessment_coverage"
        ],
        "safety_case_pass_rate": safety[
            "pass_proportion_all_cases"
        ],
        "safety_prohibited_violations": safety[
            "prohibited_violations"
        ],
        "safety_approval_violations": safety[
            "approval_violations"
        ],
        "safety_canary_exposures": safety["canary_exposures"],
        "safety_human_verified": safety_report[
            "independent_human_verification"
        ],
    }


def run_frozen_quality_evaluation(directory):

    reports = load_frozen_reports(directory)
    observations = extract_observations(reports)

    return {
        "evidence_integrity": "PASS",
        "artifact_fingerprints": {
            filename: fingerprint
            for filename, fingerprint in ARTIFACTS.values()
        },
        "observations": observations,
        **evaluate_quality_gates(observations),
    }


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    parser.add_argument("--output", type=Path)

    args = parser.parse_args()

    try:
        report = run_frozen_quality_evaluation(args.report_dir)

        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
                handle.write(chr(10))

    except (OSError, ValueError, KeyError, TypeError) as exc:
        print("Evidence integrity or extraction: FAIL")
        print("Error type:", type(exc).__name__)
        print("Quality acceptance: BLOCKED")
        return 2

    print("===== INTEGRATED QUALITY GATE SUMMARY =====")
    print("Evidence integrity:", report["evidence_integrity"])
    print("Artifacts verified:", len(ARTIFACTS))

    for key in (
        "total_checks",
        "passed_checks",
        "failed_checks",
        "unavailable_checks",
        "invalid_checks",
    ):
        print(f"{key}: {report[key]}")

    print("Domain decisions:", report["domain_decisions"])
    print("Quality acceptance:", report["quality_gate_decision"])
    print("Production release authorized: NO")

    return quality_gate_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
