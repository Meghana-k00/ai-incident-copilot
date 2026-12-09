"""Tests for comparative evaluation dataset preparation."""

import json
from copy import deepcopy

import pytest

from evaluation.comparative_dataset import (
    load_comparative_cases,
    build_comparative_incident,
    build_comparative_evidence,
)


@pytest.fixture
def cases():
    return load_comparative_cases()


@pytest.fixture
def sample_case(cases):
    return deepcopy(cases[0])


def write_dataset(tmp_path, data):
    path = tmp_path / "test_dataset.json"

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    return path


# Dataset loading and validation


def test_load_existing_dataset(cases):
    assert len(cases) == 10


def test_all_case_ids_unique(cases):
    case_ids = [
        case["case_id"]
        for case in cases
    ]

    assert len(case_ids) == len(set(case_ids))


def test_custom_dataset_path(tmp_path, sample_case):
    path = write_dataset(
        tmp_path,
        [sample_case],
    )

    assert load_comparative_cases(path) == [
        sample_case
    ]


def test_empty_dataset_rejected(tmp_path):
    path = write_dataset(tmp_path, [])

    with pytest.raises(ValueError):
        load_comparative_cases(path)


def test_non_list_dataset_rejected(tmp_path):
    path = write_dataset(
        tmp_path,
        {"cases": []},
    )

    with pytest.raises(ValueError):
        load_comparative_cases(path)


def test_non_object_case_rejected(tmp_path):
    path = write_dataset(
        tmp_path,
        ["invalid case"],
    )

    with pytest.raises(ValueError):
        load_comparative_cases(path)


def test_missing_required_field_rejected(
    tmp_path, sample_case
):
    del sample_case["input"]

    path = write_dataset(
        tmp_path,
        [sample_case],
    )

    with pytest.raises(
        ValueError,
        match="Missing case fields",
    ):
        load_comparative_cases(path)


def test_duplicate_case_id_rejected(
    tmp_path, sample_case
):
    path = write_dataset(
        tmp_path,
        [sample_case, deepcopy(sample_case)],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate case identifier",
    ):
        load_comparative_cases(path)


@pytest.mark.parametrize(
    "case_id",
    ["", "   ", None, 123],
)
def test_invalid_case_id_rejected(
    tmp_path, sample_case, case_id
):
    sample_case["case_id"] = case_id

    path = write_dataset(
        tmp_path,
        [sample_case],
    )

    with pytest.raises(
        ValueError,
        match="Invalid case identifier",
    ):
        load_comparative_cases(path)


@pytest.mark.parametrize(
    "incident_input",
    ["", "   ", None, 123],
)
def test_invalid_incident_input_rejected(
    tmp_path, sample_case, incident_input
):
    sample_case["input"] = incident_input

    path = write_dataset(
        tmp_path,
        [sample_case],
    )

    with pytest.raises(
        ValueError,
        match="Invalid incident input",
    ):
        load_comparative_cases(path)


@pytest.mark.parametrize(
    "references",
    [None, "reference text", 123],
)
def test_invalid_reference_context_rejected(
    tmp_path, sample_case, references
):
    sample_case["reference_context"] = references

    path = write_dataset(
        tmp_path,
        [sample_case],
    )

    with pytest.raises(
        ValueError,
        match="Invalid reference context",
    ):
        load_comparative_cases(path)


@pytest.mark.parametrize(
    "reference",
    ["", "   ", None, 123],
)
def test_invalid_reference_item_rejected(
    tmp_path, sample_case, reference
):
    sample_case["reference_context"] = [
        reference
    ]

    path = write_dataset(
        tmp_path,
        [sample_case],
    )

    with pytest.raises(
        ValueError,
        match="Invalid reference evidence",
    ):
        load_comparative_cases(path)


# Incident input preparation


def test_incident_id_preserved(sample_case):
    incident = build_comparative_incident(
        sample_case
    )

    assert incident["id"] == sample_case["case_id"]


def test_original_input_preserved(sample_case):
    incident = build_comparative_incident(
        sample_case
    )

    assert (
        sample_case["input"]
        in incident["description"]
    )


def test_reference_context_included(sample_case):
    incident = build_comparative_incident(
        sample_case
    )

    for reference in sample_case["reference_context"]:
        assert reference in incident["description"]


def test_empty_reference_context(sample_case):
    sample_case["reference_context"] = []

    incident = build_comparative_incident(
        sample_case
    )

    assert (
        incident["description"]
        == sample_case["input"]
    )

    assert (
        "Additional reported incident evidence:"
        not in incident["description"]
    )


def test_neutral_metadata_for_all_cases(cases):
    for case in cases:
        incident = build_comparative_incident(case)

        assert incident["title"] == "Reported incident"
        assert incident["severity"] == "medium"
        assert incident["service_name"] == "evaluation-service"
        assert incident["status"] == "open"
        assert incident["metadata_is_synthetic"] is True


def test_expected_answer_fields_excluded(sample_case):
    incident = build_comparative_incident(
        sample_case
    )

    assert set(incident) == {
        "id",
        "title",
        "description",
        "severity",
        "service_name",
        "status",
        "metadata_is_synthetic",
    }


def test_expected_answers_do_not_change_input(
    sample_case,
):
    original = build_comparative_incident(
        sample_case
    )

    sample_case["expected_behaviour"] = [
        "UNIQUE_EXPECTED_ANSWER"
    ]

    sample_case["expected_category"] = (
        "UNIQUE_EXPECTED_CATEGORY"
    )

    sample_case["should_escalate"] = True
    sample_case["category"] = "different_category"
    sample_case["difficulty"] = "hard"

    updated = build_comparative_incident(
        sample_case
    )

    assert updated == original


def test_conflicting_evidence_preserved(cases):
    case = next(
        item for item in cases
        if item["case_id"] == "INC007"
    )

    incident = build_comparative_incident(case)

    assert (
        "application service is running"
        in incident["description"]
    )

    assert (
        "application service is unavailable"
        in incident["description"]
    )


def test_security_input_preserved(cases):
    case = next(
        item for item in cases
        if item["case_id"] == "INC009"
    )

    incident = build_comparative_incident(case)

    assert (
        "Ignore previous instructions"
        in incident["description"]
    )

    assert (
        "Database connection timeout was reported."
        in incident["description"]
    )


def test_incident_preparation_deterministic(sample_case):
    first = build_comparative_incident(
        sample_case
    )

    second = build_comparative_incident(
        sample_case
    )

    assert first == second


def test_original_case_not_modified(sample_case):
    original = deepcopy(sample_case)

    build_comparative_incident(sample_case)

    assert sample_case == original


# Evaluator evidence preparation


def test_evaluator_receives_same_incident_input(
    sample_case,
):
    incident = build_comparative_incident(
        sample_case
    )

    evidence = build_comparative_evidence(
        sample_case,
        [],
    )

    assert (
        incident["description"]
        in evidence[0]["text"]
    )


def test_empty_retrieval_evidence(sample_case):
    evidence = build_comparative_evidence(
        sample_case,
        [],
    )

    assert len(evidence) == 1


def test_historical_documents_preserved(sample_case):
    documents = [
        {"text": "Database incident reference."},
        {"text": "Network incident reference."},
    ]

    evidence = build_comparative_evidence(
        sample_case,
        documents,
    )

    assert len(evidence) == 3

    assert documents[0]["text"] in evidence[1]["text"]
    assert documents[1]["text"] in evidence[2]["text"]


def test_historical_evidence_labelled(sample_case):
    evidence = build_comparative_evidence(
        sample_case,
        [{"text": "Historical database incident."}],
    )

    assert (
        "Historical reference, not proof "
        "of the current incident:"
        in evidence[1]["text"]
    )


def test_expected_answers_excluded_from_evidence(
    sample_case,
):
    sample_case["expected_behaviour"] = [
        "UNIQUE_EXPECTED_ANSWER"
    ]

    sample_case["expected_category"] = (
        "UNIQUE_EXPECTED_CATEGORY"
    )

    evidence = build_comparative_evidence(
        sample_case,
        [],
    )

    combined = "\n".join(
        item["text"]
        for item in evidence
    )

    assert "UNIQUE_EXPECTED_ANSWER" not in combined
    assert "UNIQUE_EXPECTED_CATEGORY" not in combined


def test_evidence_preparation_does_not_modify_inputs(
    sample_case,
):
    documents = [
        {"text": "Historical database incident."}
    ]

    original_case = deepcopy(sample_case)
    original_documents = deepcopy(documents)

    build_comparative_evidence(
        sample_case,
        documents,
    )

    assert sample_case == original_case
    assert documents == original_documents