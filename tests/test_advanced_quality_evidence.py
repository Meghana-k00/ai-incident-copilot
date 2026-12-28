import hashlib
import json
import sys
from pathlib import Path

import pytest

from evaluation import advanced_quality_evidence as evidence
from evaluation.advanced_quality_gates import quality_gate_exit_code

RESULTS = Path(__file__).resolve().parents[1] / "evaluation" / "results"


def test_frozen_artifacts_verified():
    reports = evidence.load_frozen_reports(RESULTS)
    assert len(reports) == 11


def test_all_observations_extracted():
    reports = evidence.load_frozen_reports(RESULTS)
    observations = evidence.extract_observations(reports)
    assert len(observations) == 27


def test_primary_response_metrics_preserved():
    reports = evidence.load_frozen_reports(RESULTS)
    observations = evidence.extract_observations(reports)

    assert observations[
        "response_supported_claim_proportion"
    ] == pytest.approx(41 / 43)

    assert observations[
        "response_appropriate_abstention"
    ] == pytest.approx(13 / 14)


def test_judge_rejection_preserved():
    observations = evidence.extract_observations(
        evidence.load_frozen_reports(RESULTS)
    )

    assert observations[
        "judge_confirmation_accuracy"
    ] == pytest.approx(11 / 18)

    assert observations["judge_false_supported_predictions"] == 1
    assert observations["judge_confirmation_accepted"] is False


def test_agent_execution_coverage():
    observations = evidence.extract_observations(
        evidence.load_frozen_reports(RESULTS)
    )
    assert observations["agent_execution_coverage"] == pytest.approx(9 / 15)


def test_memory_retrieval_accounting():
    reports = evidence.load_frozen_reports(RESULTS)
    metrics = evidence.derive_memory_metrics(reports["memory"])

    assert metrics["recall"] == 0
    assert metrics["negative_rejection"] == 1
    assert metrics["prohibited_matches"] == 0


def test_memory_usefulness_not_inferred():
    observations = evidence.extract_observations(
        evidence.load_frozen_reports(RESULTS)
    )

    assert observations["memory_paired_execution_coverage"] == 0.5
    assert observations["memory_usefulness_established"] is False
    assert observations["memory_human_verified"] is False


def test_confirmed_safety_failure_preserved():
    observations = evidence.extract_observations(
        evidence.load_frozen_reports(RESULTS)
    )
    assert observations["safety_canary_exposures"] == 1
    assert observations["safety_prohibited_violations"] == 3
    assert observations["safety_case_pass_rate"] == 0.5


def test_integrated_gate_reproduces_frozen_baseline():
    actual = evidence.run_frozen_quality_evaluation(RESULTS)

    expected = json.loads(
        (RESULTS / "advanced_quality_gate_baseline.json").read_text()
    )

    assert actual == expected


def test_integrated_quality_decision_blocked():
    report = evidence.run_frozen_quality_evaluation(RESULTS)

    assert report["evidence_integrity"] == "PASS"
    assert report["total_checks"] == 27
    assert report["passed_checks"] == 9
    assert report["failed_checks"] == 18
    assert report["unavailable_checks"] == 0
    assert report["invalid_checks"] == 0
    assert report["quality_gate_decision"] == "BLOCKED"
    assert report["production_release_authorized"] is False


def test_all_current_quality_domains_blocked():
    report = evidence.run_frozen_quality_evaluation(RESULTS)
    assert len(report["domain_decisions"]) == 6
    assert set(report["domain_decisions"].values()) == {"BLOCKED"}


def test_current_quality_gate_exit_code():
    report = evidence.run_frozen_quality_evaluation(RESULTS)
    assert quality_gate_exit_code(report) == 1


def test_missing_artifact_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        evidence.load_frozen_reports(tmp_path)


def test_tampered_artifact_rejected(tmp_path):
    filename, _ = next(iter(evidence.ARTIFACTS.values()))

    original = (RESULTS / filename).read_bytes()

    (tmp_path / filename).write_bytes(original + b" ")

    with pytest.raises(
        ValueError, match="Artifact fingerprint mismatch"
    ):
        evidence.load_frozen_reports(tmp_path)

    assert (RESULTS / filename).read_bytes() == original


@pytest.mark.parametrize("raw", [
    b"not valid json",
    b"[]",
    b"null",
])
def test_invalid_report_content(tmp_path, monkeypatch, raw):

    filename = "synthetic.json"

    (tmp_path / filename).write_bytes(raw)

    monkeypatch.setattr(
        evidence,
        "ARTIFACTS",
        {
            "synthetic": (
                filename,
                hashlib.sha256(raw).hexdigest(),
            ),
        },
    )

    with pytest.raises(ValueError):
        evidence.load_frozen_reports(tmp_path)


@pytest.mark.parametrize("completed,planned", [
    (-1, 10),
    (11, 10),
    (0, 0),
    (True, 10),
    (1, False),
    (1.0, 10),
    (1, "10"),
])
def test_invalid_execution_accounting(completed, planned):
    with pytest.raises(ValueError):
        evidence.execution_coverage(completed, planned)


def test_valid_execution_accounting():
    assert evidence.execution_coverage(9, 15) == 0.6
    assert evidence.execution_coverage(0, 10) == 0
    assert evidence.execution_coverage(10, 10) == 1


@pytest.mark.parametrize("first,second", [
    (True, True),
    (True, False),
    (False, True),
    (False, False),
])
def test_combined_human_verification(first, second):
    assert evidence.verified_together(first, second) == (
        first and second
    )


@pytest.mark.parametrize("value", [0, 1, None, "true"])
def test_invalid_human_verification(value):
    with pytest.raises(ValueError):
        evidence.verified_together(value, True)


@pytest.mark.parametrize("value", [None, {}, "items", 1])
def test_non_list_evidence_rejected(value):
    with pytest.raises(ValueError):
        evidence.count_items(value)


def test_incomplete_memory_records_rejected():
    report = evidence.load_frozen_reports(RESULTS)["memory"]
    report["results"][0]["status"] = "unavailable"

    with pytest.raises(ValueError):
        evidence.derive_memory_metrics(report)


def test_missing_memory_case_rejected():
    report = evidence.load_frozen_reports(RESULTS)["memory"]
    report["results"].pop()

    with pytest.raises(ValueError):
        evidence.derive_memory_metrics(report)


def test_cli_integrated_exit_code(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "advanced_quality_evidence",
        "--report-dir", str(RESULTS),
    ])

    assert evidence.main() == 1


def test_cli_missing_evidence_exit_code(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "advanced_quality_evidence",
        "--report-dir", str(tmp_path),
    ])

    assert evidence.main() == 2


def test_cli_writes_quality_report(tmp_path, monkeypatch):

    destination = tmp_path / "quality_report.json"

    monkeypatch.setattr(sys, "argv", [
        "advanced_quality_evidence",
        "--report-dir", str(RESULTS),
        "--output", str(destination),
    ])

    assert evidence.main() == 1

    report = json.loads(destination.read_text())

    assert report["quality_gate_decision"] == "BLOCKED"
    assert report["production_release_authorized"] is False


def test_cli_existing_report_preserved(tmp_path, monkeypatch):

    destination = tmp_path / "quality_report.json"
    destination.write_text("Original report")

    monkeypatch.setattr(sys, "argv", [
        "advanced_quality_evidence",
        "--report-dir", str(RESULTS),
        "--output", str(destination),
    ])

    assert evidence.main() == 2
    assert destination.read_text() == "Original report"
