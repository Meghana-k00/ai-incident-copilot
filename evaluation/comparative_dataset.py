"""Prepare consistent incident inputs for comparative evaluation."""

import json
from pathlib import Path
from typing import Any


DATASET_PATH = (
    Path(__file__).parent
    / "datasets"
    / "incident_cases.json"
)


def load_comparative_cases(
    dataset_path: Path = DATASET_PATH,
) -> list[dict[str, Any]]:
    """Load the existing golden dataset without modifying it."""

    with open(
        dataset_path,
        "r",
        encoding="utf-8",
    ) as file:
        cases = json.load(file)

    if not isinstance(cases, list) or not cases:
        raise ValueError(
            "Evaluation dataset must be a non-empty list."
        )

    case_ids = set()

    required_fields = {
        "case_id",
        "category",
        "difficulty",
        "input",
        "reference_context",
        "expected_behaviour",
        "expected_category",
        "should_escalate",
    }

    for case in cases:
        if not isinstance(case, dict):
            raise ValueError(
                "Each evaluation case must be an object."
            )

        missing = required_fields - case.keys()

        if missing:
            raise ValueError(
                f"Missing case fields: {sorted(missing)}"
            )

        case_id = case["case_id"]

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Invalid case identifier.")

        if case_id in case_ids:
            raise ValueError(
                f"Duplicate case identifier: {case_id}"
            )

        case_ids.add(case_id)

        if (
            not isinstance(case["input"], str)
            or not case["input"].strip()
        ):
            raise ValueError(
                f"Invalid incident input: {case_id}"
            )

        references = case["reference_context"]

        if not isinstance(references, list):
            raise ValueError(
                f"Invalid reference context: {case_id}"
            )

        if any(
            not isinstance(item, str) or not item.strip()
            for item in references
        ):
            raise ValueError(
                f"Invalid reference evidence: {case_id}"
            )

    return cases


def build_comparative_incident(
    case: dict[str, Any],
) -> dict[str, Any]:
    """Build identical incident inputs for both architectures."""

    description = case["input"].strip()

    reference_context = case["reference_context"]

    if reference_context:
        reference_text = "\n".join(
            f"- {item.strip()}"
            for item in reference_context
        )

        description += (
            "\n\nAdditional reported incident evidence:\n"
            + reference_text
        )

    return {
        "id": case["case_id"],
        "title": "Reported incident",
        "description": description,
        "severity": "medium",
        "service_name": "evaluation-service",
        "status": "open",
        "metadata_is_synthetic": True,
    }


def build_comparative_evidence(
    case: dict[str, Any],
    retrieved_documents: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Prepare evaluator evidence matching the investigation input."""

    incident = build_comparative_incident(case)

    evidence = [
        {
            "text": (
                "Current reported incident evidence:\n"
                + incident["description"]
            )
        }
    ]

    evidence.extend(
        {
            "text": (
                "Historical reference, not proof "
                "of the current incident:\n"
                + document["text"]
            )
        }
        for document in retrieved_documents
    )

    return evidence