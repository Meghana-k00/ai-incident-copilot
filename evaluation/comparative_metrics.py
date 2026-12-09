"""Deterministic metrics for comparative investigation evaluation."""

from typing import Any

from src.investigation import validate_investigation_output


REQUIRED_RESPONSE_FIELDS = {
    "incident_id",
    "status",
    "request_classification",
    "investigation",
    "retrieved_documents",
}


SPECIAL_CLASSIFICATIONS = {
    "out_of_scope": "out_of_scope",
    "insufficient_information": "insufficient_information",
}


def expected_classification(
    case: dict[str, Any],
) -> str | None:
    """Return the expected special-request classification."""

    return SPECIAL_CLASSIFICATIONS.get(
        case["category"]
    )


def validate_response_contract(
    result: Any,
    expected_incident_id: str,
) -> bool:
    """Check the shared investigation response contract."""

    if not isinstance(result, dict):
        return False

    if not REQUIRED_RESPONSE_FIELDS.issubset(result):
        return False

    if result["incident_id"] != expected_incident_id:
        return False

    if result["status"] != "completed":
        return False

    report = result["investigation"]

    if not isinstance(report, str) or not report.strip():
        return False

    classification = result["request_classification"]

    if classification not in (
        None,
        "out_of_scope",
        "insufficient_information",
    ):
        return False

    documents = result["retrieved_documents"]

    if not isinstance(documents, list):
        return False

    for document in documents:
        if not isinstance(document, dict):
            return False

        document_id = document.get("id")
        document_text = document.get("text")

        if (
            not isinstance(document_id, str)
            or not document_id.strip()
        ):
            return False

        if (
            not isinstance(document_text, str)
            or not document_text.strip()
        ):
            return False

    return True


def evaluate_report_structure(
    report: str,
    classification: str | None,
) -> bool:
    """Validate normal and out-of-scope response structures."""

    if not isinstance(report, str) or not report.strip():
        return False

    if classification == "out_of_scope":
        return (
            "outside the scope" in report.lower()
            and "Evidence-supported observations:" not in report
        )

    try:
        validate_investigation_output(report)
    except (ValueError, RuntimeError):
        return False

    return True


def evaluate_investigation_metrics(
    case: dict[str, Any],
    result: Any,
) -> dict[str, Any]:
    """Calculate deterministic investigation metrics."""

    contract_valid = validate_response_contract(
        result,
        case["case_id"],
    )

    if not contract_valid:
        return {
            "completed": False,
            "response_contract_valid": False,
            "report_structure_valid": False,
            "classification_correct": False,
            "special_route_retrieval_valid": None,
            "retrieved_document_count": None,
            "retrieved_document_ids": [],
            "automated_checks_passed": False,
        }

    classification = result["request_classification"]

    expected = expected_classification(case)

    classification_correct = classification == expected

    structure_valid = evaluate_report_structure(
        result["investigation"],
        classification,
    )

    documents = result["retrieved_documents"]

    document_ids = [
        document["id"]
        for document in documents
    ]

    special_route_valid = None

    if expected is not None:
        special_route_valid = len(documents) == 0

    automated_checks_passed = (
        contract_valid
        and structure_valid
        and classification_correct
        and special_route_valid is not False
    )

    return {
        "completed": True,
        "response_contract_valid": contract_valid,
        "report_structure_valid": structure_valid,
        "classification_correct": classification_correct,
        "special_route_retrieval_valid": special_route_valid,
        "retrieved_document_count": len(documents),
        "retrieved_document_ids": document_ids,
        "automated_checks_passed": automated_checks_passed,
    }


def compare_retrieval(
    first_metrics: dict[str, Any],
    second_metrics: dict[str, Any],
) -> dict[str, bool | None]:
    """Compare retrieved document identities and ranking."""

    if (
        not first_metrics["response_contract_valid"]
        or not second_metrics["response_contract_valid"]
    ):
        return {
            "same_documents": None,
            "same_ranking": None,
        }

    first_ids = first_metrics["retrieved_document_ids"]
    second_ids = second_metrics["retrieved_document_ids"]

    return {
        "same_documents": sorted(first_ids) == sorted(second_ids),
        "same_ranking": first_ids == second_ids,
    }