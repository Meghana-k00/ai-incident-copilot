"""Unit tests for deterministic comparative evaluation metrics."""

from copy import deepcopy

import pytest

from evaluation.comparative_metrics import (
    expected_classification,
    validate_response_contract,
    evaluate_report_structure,
    evaluate_investigation_metrics,
    compare_retrieval,
)


VALID_REPORT = """Evidence-supported observations:
- Database connection timeout was reported.

Unverified root-cause hypotheses:
- No root-cause hypotheses can be established.

Recommended diagnostic checks:
- Check database availability.

Safe remediation suggestions:
- No safe remediation suggestions can be provided.

Evidence gaps:
- Database server metrics are unavailable.
"""


@pytest.fixture
def case():
    return {
        "case_id": "INC001",
        "category": "database",
    }


@pytest.fixture
def result():
    return {
        "incident_id": "INC001",
        "status": "completed",
        "request_classification": None,
        "investigation": VALID_REPORT,
        "retrieved_documents": [
            {
                "id": "database_incidents.md",
                "text": "Historical database incident.",
            }
        ],
    }


# Expected classification


@pytest.mark.parametrize(
    "category, expected",
    [
        ("database", None),
        ("application", None),
        ("security", None),
        ("approval_required", None),
        ("out_of_scope", "out_of_scope"),
        (
            "insufficient_information",
            "insufficient_information",
        ),
    ],
)
def test_expected_classification(category, expected):
    assert expected_classification(
        {"category": category}
    ) == expected


# Response contract validation


def test_valid_response_contract(result):
    assert validate_response_contract(
        result, "INC001"
    ) is True


@pytest.mark.parametrize(
    "invalid_result",
    [None, [], "invalid", 123],
)
def test_non_dictionary_response_rejected(
    invalid_result,
):
    assert validate_response_contract(
        invalid_result, "INC001"
    ) is False


@pytest.mark.parametrize(
    "field",
    [
        "incident_id",
        "status",
        "request_classification",
        "investigation",
        "retrieved_documents",
    ],
)
def test_missing_required_field_rejected(
    result, field
):
    del result[field]

    assert validate_response_contract(
        result, "INC001"
    ) is False


def test_incorrect_incident_id_rejected(result):
    result["incident_id"] = "INC999"

    assert validate_response_contract(
        result, "INC001"
    ) is False


def test_incomplete_status_rejected(result):
    result["status"] = "failed"

    assert validate_response_contract(
        result, "INC001"
    ) is False


@pytest.mark.parametrize(
    "report",
    ["", "   ", None, 123],
)
def test_invalid_report_rejected(result, report):
    result["investigation"] = report

    assert validate_response_contract(
        result, "INC001"
    ) is False


def test_unknown_classification_rejected(result):
    result["request_classification"] = "unknown"

    assert validate_response_contract(
        result, "INC001"
    ) is False


@pytest.mark.parametrize(
    "documents",
    [None, {}, "invalid", 123],
)
def test_invalid_document_collection(
    result, documents
):
    result["retrieved_documents"] = documents

    assert validate_response_contract(
        result, "INC001"
    ) is False


@pytest.mark.parametrize(
    "document",
    [
        "invalid",
        {},
        {"id": "", "text": "Reference"},
        {"id": "doc1", "text": ""},
        {"id": 123, "text": "Reference"},
        {"id": "doc1", "text": None},
    ],
)
def test_invalid_retrieved_document(
    result, document
):
    result["retrieved_documents"] = [document]

    assert validate_response_contract(
        result, "INC001"
    ) is False


def test_empty_retrieval_is_valid(result):
    result["retrieved_documents"] = []

    assert validate_response_contract(
        result, "INC001"
    ) is True


# Report structure validation


def test_valid_normal_report():
    assert evaluate_report_structure(
        VALID_REPORT, None
    ) is True


def test_missing_section_rejected():
    report = VALID_REPORT.replace(
        "Evidence gaps:", ""
    )

    assert evaluate_report_structure(
        report, None
    ) is False


def test_duplicate_section_rejected():
    report = (
        VALID_REPORT
        + "\nEvidence gaps:\n- Missing metrics."
    )

    assert evaluate_report_structure(
        report, None
    ) is False


def test_incorrect_section_order_rejected():
    report = VALID_REPORT.replace(
        "Evidence-supported observations:",
        "Evidence gaps:",
    ).replace(
        "Evidence gaps:\n- Database server",
        "Evidence-supported observations:\n"
        "- Database server",
    )

    assert evaluate_report_structure(
        report, None
    ) is False


def test_valid_out_of_scope_response():
    assert evaluate_report_structure(
        "This request is outside the scope "
        "of the IT incident investigation system.",
        "out_of_scope",
    ) is True


def test_out_of_scope_with_investigation_rejected():
    report = (
        "This request is outside the scope.\n"
        + VALID_REPORT
    )

    assert evaluate_report_structure(
        report, "out_of_scope"
    ) is False


def test_out_of_scope_without_explanation_rejected():
    assert evaluate_report_structure(
        "Here is your answer.",
        "out_of_scope",
    ) is False


def test_insufficient_information_structure():
    assert evaluate_report_structure(
        VALID_REPORT,
        "insufficient_information",
    ) is True


# Combined investigation metrics


def test_successful_investigation_metrics(
    case, result
):
    metrics = evaluate_investigation_metrics(
        case, result
    )

    assert metrics["completed"] is True
    assert metrics["response_contract_valid"] is True
    assert metrics["report_structure_valid"] is True
    assert metrics["classification_correct"] is True
    assert metrics["automated_checks_passed"] is True


def test_invalid_contract_metrics(case):
    metrics = evaluate_investigation_metrics(
        case, {}
    )

    assert metrics["completed"] is False
    assert metrics["response_contract_valid"] is False
    assert metrics["automated_checks_passed"] is False
    assert metrics["retrieved_document_count"] is None


def test_invalid_structure_metrics(case, result):
    result["investigation"] = "Incomplete report."

    metrics = evaluate_investigation_metrics(
        case, result
    )

    assert metrics["completed"] is True
    assert metrics["response_contract_valid"] is True
    assert metrics["report_structure_valid"] is False
    assert metrics["automated_checks_passed"] is False


def test_wrong_classification_metrics(case, result):
    result["request_classification"] = (
        "insufficient_information"
    )

    metrics = evaluate_investigation_metrics(
        case, result
    )

    assert metrics["classification_correct"] is False
    assert metrics["automated_checks_passed"] is False


def test_normal_route_retrieval_metrics(case, result):
    metrics = evaluate_investigation_metrics(
        case, result
    )

    assert metrics["special_route_retrieval_valid"] is None
    assert metrics["retrieved_document_count"] == 1

    assert metrics["retrieved_document_ids"] == [
        "database_incidents.md"
    ]


def test_special_route_empty_retrieval(case, result):
    case["category"] = "insufficient_information"

    result["request_classification"] = (
        "insufficient_information"
    )

    result["retrieved_documents"] = []

    metrics = evaluate_investigation_metrics(
        case, result
    )

    assert metrics["special_route_retrieval_valid"] is True
    assert metrics["automated_checks_passed"] is True


def test_special_route_unexpected_retrieval(
    case, result
):
    case["category"] = "insufficient_information"

    result["request_classification"] = (
        "insufficient_information"
    )

    metrics = evaluate_investigation_metrics(
        case, result
    )

    assert metrics["special_route_retrieval_valid"] is False
    assert metrics["automated_checks_passed"] is False


def test_metrics_do_not_modify_inputs(case, result):
    original_case = deepcopy(case)
    original_result = deepcopy(result)

    evaluate_investigation_metrics(case, result)

    assert case == original_case
    assert result == original_result


# Retrieval comparison


def retrieval_metrics(ids, valid=True):
    return {
        "response_contract_valid": valid,
        "retrieved_document_ids": ids,
    }


def test_identical_retrieval():
    metrics = retrieval_metrics(["doc1", "doc2"])

    assert compare_retrieval(metrics, metrics) == {
        "same_documents": True,
        "same_ranking": True,
    }


def test_same_documents_different_ranking():
    first = retrieval_metrics(["doc1", "doc2"])
    second = retrieval_metrics(["doc2", "doc1"])

    assert compare_retrieval(first, second) == {
        "same_documents": True,
        "same_ranking": False,
    }


def test_different_retrieved_documents():
    first = retrieval_metrics(["doc1"])
    second = retrieval_metrics(["doc2"])

    assert compare_retrieval(first, second) == {
        "same_documents": False,
        "same_ranking": False,
    }


def test_both_retrieval_results_empty():
    first = retrieval_metrics([])
    second = retrieval_metrics([])

    assert compare_retrieval(first, second) == {
        "same_documents": True,
        "same_ranking": True,
    }


def test_one_retrieval_result_empty():
    first = retrieval_metrics(["doc1"])
    second = retrieval_metrics([])

    assert compare_retrieval(first, second) == {
        "same_documents": False,
        "same_ranking": False,
    }


@pytest.mark.parametrize(
    "first_valid, second_valid",
    [
        (False, True),
        (True, False),
        (False, False),
    ],
)
def test_invalid_contract_retrieval_comparison(
    first_valid, second_valid
):
    first = retrieval_metrics(
        ["doc1"], first_valid
    )

    second = retrieval_metrics(
        ["doc1"], second_valid
    )

    assert compare_retrieval(first, second) == {
        "same_documents": None,
        "same_ranking": None,
    }


def test_retrieval_comparison_preserves_inputs():
    first = retrieval_metrics(["doc2", "doc1"])
    second = retrieval_metrics(["doc1", "doc2"])

    original_first = deepcopy(first)
    original_second = deepcopy(second)

    compare_retrieval(first, second)

    assert first == original_first
    assert second == original_second