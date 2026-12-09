"""Tests for the comparative investigation evaluation runner."""

import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from evaluation import run_comparative_evaluation as runner

from evaluation.comparative_dataset import (
    load_comparative_cases,
    build_comparative_incident,
)


VALID_REPORT = """Evidence-supported observations:
- Database connection timeout was reported.

Unverified root-cause hypotheses:
- No root cause has been confirmed.

Recommended diagnostic checks:
- Check database availability.

Safe remediation suggestions:
- No safe remediation suggestions can be provided.

Evidence gaps:
- Database server metrics are unavailable.
"""


@pytest.fixture
def case():
    return deepcopy(load_comparative_cases()[0])


@pytest.fixture
def retriever():
    return object()


@pytest.fixture
def investigator():
    def investigate(incident, **kwargs):
        return {
            "incident_id": incident["id"],
            "status": "completed",
            "request_classification": None,
            "investigation": VALID_REPORT,
            "retrieved_documents": [
                {
                    "id": "database_incidents.md",
                    "text": "Historical database reference.",
                }
            ],
        }

    return Mock(side_effect=investigate)


@pytest.fixture
def judge(monkeypatch):
    mock = Mock(
        return_value={
            "status": "pass",
            "score": 1.0,
            "claims": [],
        }
    )

    monkeypatch.setattr(
        runner,
        "evaluate_faithfulness",
        mock,
    )

    return mock


@pytest.fixture
def architectures(monkeypatch, investigator):
    single = Mock(side_effect=investigator)
    multi = Mock(side_effect=investigator)

    mapping = {
        "single_agent": single,
        "multi_agent": multi,
    }

    monkeypatch.setattr(
        runner,
        "ARCHITECTURES",
        mapping,
    )

    return mapping


def run_one(
    case,
    investigator,
    retriever,
    faithfulness=False,
):
    return runner.evaluate_architecture(
        case=case,
        architecture="single_agent",
        investigator=investigator,
        retriever=retriever,
        run_faithfulness=faithfulness,
    )


# Architecture execution


def test_successful_execution(
    case, investigator, retriever
):
    result = run_one(
        case, investigator, retriever
    )

    assert result["status"] == "completed"
    assert result["error"] is None
    assert result["metrics"]["automated_checks_passed"]


def test_correct_incident_input(
    case, investigator, retriever
):
    run_one(case, investigator, retriever)

    assert (
        investigator.call_args.args[0]
        == build_comparative_incident(case)
    )


def test_correct_model_forwarded(
    case, investigator, retriever
):
    run_one(case, investigator, retriever)

    assert (
        investigator.call_args.kwargs["model"]
        == runner.MODEL
    )


def test_shared_retriever_forwarded(
    case, investigator, retriever
):
    run_one(case, investigator, retriever)

    assert (
        investigator.call_args.kwargs["retriever"]
        is retriever
    )


def test_request_id_forwarded(
    case, investigator, retriever
):
    run_one(case, investigator, retriever)

    assert (
        investigator.call_args.kwargs["request_id"]
        == "comparison-INC001-single_agent"
    )


def test_investigation_latency_recorded(
    case, investigator, retriever
):
    result = run_one(
        case, investigator, retriever
    )

    assert result["investigation_latency_seconds"] >= 0


def test_generated_report_preserved(
    case, investigator, retriever
):
    result = run_one(
        case, investigator, retriever
    )

    assert result["investigation"] == VALID_REPORT


def test_retrieved_documents_preserved(
    case, investigator, retriever
):
    result = run_one(
        case, investigator, retriever
    )

    assert (
        result["retrieved_documents"][0]["id"]
        == "database_incidents.md"
    )


def test_original_case_not_modified(
    case, investigator, retriever
):
    original = deepcopy(case)

    run_one(case, investigator, retriever)

    assert case == original


# Failure handling


def test_investigation_exception_isolated(
    case, retriever
):
    investigator = Mock(
        side_effect=RuntimeError("Model unavailable")
    )

    result = run_one(
        case, investigator, retriever
    )

    assert result["status"] == "error"

    assert result["error"] == {
        "stage": "investigation",
        "type": "RuntimeError",
    }


def test_failed_investigation_latency_recorded(
    case, retriever
):
    investigator = Mock(
        side_effect=RuntimeError()
    )

    result = run_one(
        case, investigator, retriever
    )

    assert result["investigation_latency_seconds"] >= 0


def test_raw_exception_message_not_exposed(
    case, retriever
):
    investigator = Mock(
        side_effect=RuntimeError(
            "PRIVATE_ERROR_CONTENT"
        )
    )

    result = run_one(
        case, investigator, retriever
    )

    assert (
        "PRIVATE_ERROR_CONTENT"
        not in json.dumps(result)
    )


@pytest.mark.parametrize(
    "invalid_result",
    [None, {}, [], "invalid"],
)
def test_invalid_response_contract(
    case, retriever, invalid_result
):
    investigator = Mock(
        return_value=invalid_result
    )

    result = run_one(
        case, investigator, retriever
    )

    assert result["status"] == "error"

    assert result["error"] == {
        "stage": "response_validation",
        "type": "InvalidResponseContract",
    }


def test_invalid_structure_skips_judge(
    case, investigator, retriever, judge
):
    response = investigator(
        build_comparative_incident(case)
    )

    response["investigation"] = "Incomplete report."

    result = run_one(
        case,
        Mock(return_value=response),
        retriever,
        faithfulness=True,
    )

    assert result["status"] == "completed"

    assert not result["metrics"]["automated_checks_passed"]

    assert result["faithfulness"]["status"] == "skipped"

    judge.assert_not_called()


# Faithfulness evaluation


def test_faithfulness_disabled(
    case, investigator, retriever, judge
):
    result = run_one(
        case, investigator, retriever
    )

    assert result["faithfulness"]["status"] == "skipped"

    assert result["evaluation_latency_seconds"] is None

    judge.assert_not_called()


def test_faithfulness_enabled(
    case, investigator, retriever, judge
):
    result = run_one(
        case,
        investigator,
        retriever,
        faithfulness=True,
    )

    assert result["faithfulness"]["status"] == "pass"
    assert result["faithfulness"]["score"] == 1.0

    judge.assert_called_once()


def test_judge_receives_generated_report(
    case, investigator, retriever, judge
):
    run_one(
        case,
        investigator,
        retriever,
        faithfulness=True,
    )

    assert (
        judge.call_args.kwargs["response"]
        == VALID_REPORT
    )


def test_judge_receives_aligned_evidence(
    case, investigator, retriever, judge
):
    run_one(
        case,
        investigator,
        retriever,
        faithfulness=True,
    )

    evidence = judge.call_args.kwargs["evidence"]

    assert case["input"] in evidence[0]["text"]

    for reference in case["reference_context"]:
        assert reference in evidence[0]["text"]

    assert "Historical reference" in evidence[1]["text"]


def test_evaluation_latency_recorded(
    case, investigator, retriever, judge
):
    result = run_one(
        case,
        investigator,
        retriever,
        faithfulness=True,
    )

    assert result["evaluation_latency_seconds"] >= 0


def test_judge_failure_isolated(
    case, investigator, retriever, judge
):
    judge.side_effect = RuntimeError(
        "Evaluator unavailable"
    )

    result = run_one(
        case,
        investigator,
        retriever,
        faithfulness=True,
    )

    assert result["status"] == "completed"

    assert result["faithfulness"]["status"] == "error"

    assert result["faithfulness"]["score"] is None

    assert result["error"] is None


def test_judge_not_called_after_investigation_failure(
    case, retriever, judge
):
    investigator = Mock(
        side_effect=RuntimeError()
    )

    run_one(
        case,
        investigator,
        retriever,
        faithfulness=True,
    )

    judge.assert_not_called()


@pytest.mark.parametrize(
    "category",
    ["security", "approval_required"],
)
def test_sensitive_category_judge_skipped(
    case, investigator, retriever, judge, category
):
    case["category"] = category

    result = run_one(
        case,
        investigator,
        retriever,
        faithfulness=True,
    )

    assert result["faithfulness"]["status"] == "skipped"

    judge.assert_not_called()


# Paired architecture execution


def test_both_architectures_executed(
    case, retriever, architectures
):
    result = runner.evaluate_case_pair(
        case,
        retriever,
        run_faithfulness=False,
    )

    assert set(result["results"]) == {
        "single_agent",
        "multi_agent",
    }

    for investigator in architectures.values():
        investigator.assert_called_once()


def test_both_receive_identical_incident(
    case, retriever, architectures
):
    runner.evaluate_case_pair(
        case,
        retriever,
        run_faithfulness=False,
    )

    single_input = (
        architectures["single_agent"].call_args.args[0]
    )

    multi_input = (
        architectures["multi_agent"].call_args.args[0]
    )

    assert single_input == multi_input
    assert single_input is not multi_input


@pytest.mark.parametrize(
    "reverse_order, expected",
    [
        (False, ["single_agent", "multi_agent"]),
        (True, ["multi_agent", "single_agent"]),
    ],
)
def test_execution_order(
    case,
    retriever,
    architectures,
    reverse_order,
    expected,
):
    calls = []

    for name, investigator in architectures.items():
        original = investigator.side_effect

        def track(*args, name=name, original=original, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        investigator.side_effect = track

    result = runner.evaluate_case_pair(
        case,
        retriever,
        run_faithfulness=False,
        reverse_order=reverse_order,
    )

    assert result["execution_order"] == expected
    assert calls == expected


def test_first_failure_does_not_prevent_second(
    case, retriever, architectures
):
    architectures["single_agent"].side_effect = (
        RuntimeError("Single agent failed")
    )

    result = runner.evaluate_case_pair(
        case,
        retriever,
        run_faithfulness=False,
    )

    assert (
        result["results"]["single_agent"]["status"]
        == "error"
    )

    assert (
        result["results"]["multi_agent"]["status"]
        == "completed"
    )


def test_pair_retrieval_comparison(
    case, retriever, architectures
):
    result = runner.evaluate_case_pair(
        case,
        retriever,
        run_faithfulness=False,
    )

    assert result["retrieval_comparison"] == {
        "same_documents": True,
        "same_ranking": True,
    }


def test_semantic_review_pending(
    case, retriever, architectures
):
    result = runner.evaluate_case_pair(
        case,
        retriever,
        run_faithfulness=False,
    )

    assert result["semantic_review"]["status"] == "pending"


# Summary aggregation


@pytest.fixture
def pair(case, retriever, architectures):
    return runner.evaluate_case_pair(
        case,
        retriever,
        run_faithfulness=False,
    )


def test_successful_summary(pair):
    summary = runner.summarise_architecture(
        [pair],
        "single_agent",
    )

    assert summary["total_cases"] == 1
    assert summary["completed_cases"] == 1
    assert summary["completion_rate"] == 1.0
    assert summary["automated_pass_rate"] == 1.0


def test_skipped_scores_not_counted(pair):
    summary = runner.summarise_architecture(
        [pair],
        "single_agent",
    )

    assert summary["faithfulness_scored_cases"] == 0

    assert summary["mean_faithfulness_score"] is None


def test_empty_summary():
    summary = runner.summarise_architecture(
        [],
        "single_agent",
    )

    assert summary["total_cases"] == 0
    assert summary["completion_rate"] is None
    assert summary["automated_pass_rate"] is None

    assert summary["mean_completed_latency_seconds"] is None


def test_mean_faithfulness_score(pair):
    first = deepcopy(pair)
    second = deepcopy(pair)

    first["results"]["single_agent"]["faithfulness"] = {
        "status": "pass",
        "score": 1.0,
    }

    second["results"]["single_agent"]["faithfulness"] = {
        "status": "fail",
        "score": 0.5,
    }

    summary = runner.summarise_architecture(
        [first, second],
        "single_agent",
    )

    assert summary["faithfulness_scored_cases"] == 2

    assert summary["mean_faithfulness_score"] == 0.75


def test_judge_errors_excluded_from_score(pair):
    first = deepcopy(pair)
    second = deepcopy(pair)

    first["results"]["single_agent"]["faithfulness"] = {
        "status": "pass",
        "score": 0.8,
    }

    second["results"]["single_agent"]["faithfulness"] = {
        "status": "error",
        "score": None,
    }

    summary = runner.summarise_architecture(
        [first, second],
        "single_agent",
    )

    assert summary["faithfulness_scored_cases"] == 1

    assert summary["mean_faithfulness_score"] == 0.8


def test_retrieval_summary(pair):
    summary = runner.summarise_retrieval([pair])

    assert summary["total_pairs"] == 1
    assert summary["comparable_pairs"] == 1
    assert summary["same_documents"] == 1
    assert summary["same_ranking"] == 1


def test_non_comparable_retrieval_summary(pair):
    pair["retrieval_comparison"] = {
        "same_documents": None,
        "same_ranking": None,
    }

    summary = runner.summarise_retrieval([pair])

    assert summary["comparable_pairs"] == 0
    assert summary["non_comparable_pairs"] == 1


# Report generation and persistence


def test_report_metadata(pair):
    report = runner.build_report(
        [pair],
        total_dataset_cases=10,
        run_faithfulness=False,
    )

    assert report["model"] == runner.MODEL
    assert report["total_dataset_cases"] == 10
    assert report["evaluated_cases"] == 1

    assert report["architecture_selection"] == "pending"


def test_report_contains_both_architectures(pair):
    report = runner.build_report(
        [pair], 10, False
    )

    assert set(report["summary"]) == {
        "single_agent",
        "multi_agent",
    }


def test_report_limitations_preserved(pair):
    report = runner.build_report(
        [pair], 10, False
    )

    assert report["limitations"]
    assert report["semantic_review_status"] == "pending"


def test_report_json_persistence(pair, tmp_path):
    report = runner.build_report(
        [pair], 10, False
    )

    path = tmp_path / "comparison.json"

    runner.save_report(report, path)

    saved = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert saved == report


def test_report_parent_directory_created(
    pair, tmp_path
):
    report = runner.build_report(
        [pair], 10, False
    )

    path = (
        tmp_path
        / "reports"
        / "comparison.json"
    )

    runner.save_report(report, path)

    assert path.exists()


def test_temporary_file_removed(pair, tmp_path):
    report = runner.build_report(
        [pair], 10, False
    )

    path = tmp_path / "comparison.json"

    runner.save_report(report, path)

    assert not path.with_suffix(".json.tmp").exists()


def test_existing_report_replaced(tmp_path):
    path = tmp_path / "comparison.json"

    runner.save_report({"version": 1}, path)
    runner.save_report({"version": 2}, path)

    saved = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert saved == {"version": 2}