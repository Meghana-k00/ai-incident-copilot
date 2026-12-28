"""Unit tests for structured agent data contracts."""

import pytest
from pydantic import ValidationError

from src.agents.schemas import (
    EvidenceObservation,
    EvidenceAgentInput,
    EvidenceAgentOutput,
    KnowledgeReference,
    DiagnosisAgentInput,
    RootCauseHypothesis,
    DiagnosticCheck,
    DiagnosisAgentOutput,
    RemediationSuggestion,
    RemediationAgentInput,
    RemediationAgentOutput,
)


@pytest.fixture
def observation():
    return EvidenceObservation(
        evidence_id="E1",
        observation="Database timeout reported.",
        source_excerpt="Database timeout",
    )


@pytest.fixture
def evidence(observation):
    return EvidenceAgentOutput(
        observations=[observation],
        evidence_gaps=["Database metrics unavailable."],
    )


@pytest.fixture
def hypothesis():
    return RootCauseHypothesis(
        hypothesis_id="H1",
        hypothesis="Possible connection issue.",
        supporting_evidence_ids=["E1"],
        verification_required="Check connectivity.",
    )


@pytest.fixture
def diagnosis(hypothesis):
    return DiagnosisAgentOutput(
        hypotheses=[hypothesis]
    )


@pytest.fixture
def remediation_data():
    return {
        "recommendation": "Adjust connection settings.",
        "required_condition": "Incorrect settings verified.",
        "supporting_evidence_ids": ["E1"],
        "related_hypothesis_id": "H1",
        "requires_human_approval": True,
    }


def test_valid_observation(observation):
    assert observation.evidence_id == "E1"


@pytest.mark.parametrize(
    "invalid_id",
    ["", "E0", "E-1", "H1", "e1", "E01"],
)
def test_invalid_evidence_id(invalid_id):
    with pytest.raises(ValidationError):
        EvidenceObservation(
            evidence_id=invalid_id,
            observation="Database timeout.",
            source_excerpt="Database timeout",
        )


def test_empty_observation():
    with pytest.raises(ValidationError):
        EvidenceObservation(
            evidence_id="E1",
            observation=" ",
            source_excerpt="Database timeout",
        )


def test_empty_source_excerpt():
    with pytest.raises(ValidationError):
        EvidenceObservation(
            evidence_id="E1",
            observation="Database timeout.",
            source_excerpt=" ",
        )


def test_unexpected_field_rejected():
    with pytest.raises(ValidationError):
        EvidenceObservation(
            evidence_id="E1",
            observation="Database timeout.",
            source_excerpt="Database timeout",
            unexpected_field="invalid",
        )


def test_duplicate_evidence_ids(observation):
    with pytest.raises(ValidationError):
        EvidenceAgentOutput(
            observations=[observation, observation],
            evidence_gaps=["Metrics unavailable."],
        )


def test_empty_evidence_gaps():
    with pytest.raises(ValidationError):
        EvidenceAgentOutput(evidence_gaps=[])


def test_blank_evidence_gap():
    with pytest.raises(ValidationError):
        EvidenceAgentOutput(evidence_gaps=[" "])


def test_empty_observations_allowed():
    result = EvidenceAgentOutput(
        evidence_gaps=["Insufficient incident details."]
    )
    assert result.observations == []


def test_strict_boolean_validation():
    with pytest.raises(ValidationError):
        EvidenceAgentOutput(
            evidence_gaps=["Metrics unavailable."],
            suspicious_instruction_detected="true",
        )


def test_valid_hypothesis(hypothesis):
    assert hypothesis.hypothesis_id == "H1"
    assert hypothesis.supporting_evidence_ids == ["E1"]


def test_hypothesis_requires_evidence():
    with pytest.raises(ValidationError):
        RootCauseHypothesis(
            hypothesis_id="H1",
            hypothesis="Possible connection issue.",
            supporting_evidence_ids=[],
            verification_required="Check connectivity.",
        )


def test_invalid_hypothesis_id():
    with pytest.raises(ValidationError):
        RootCauseHypothesis(
            hypothesis_id="E1",
            hypothesis="Possible connection issue.",
            supporting_evidence_ids=["E1"],
            verification_required="Check connectivity.",
        )


def test_duplicate_hypothesis_ids(hypothesis):
    with pytest.raises(ValidationError):
        DiagnosisAgentOutput(
            hypotheses=[hypothesis, hypothesis]
        )


def test_maximum_two_hypotheses(hypothesis):
    hypotheses = [
        hypothesis.model_copy(
            update={"hypothesis_id": f"H{i}"}
        )
        for i in range(1, 4)
    ]

    with pytest.raises(ValidationError):
        DiagnosisAgentOutput(hypotheses=hypotheses)


def test_empty_diagnosis_allowed():
    result = DiagnosisAgentOutput()

    assert result.hypotheses == []
    assert result.diagnostic_checks == []


def test_valid_diagnostic_check():
    result = DiagnosticCheck(
        check="Check database connectivity.",
        purpose="Verify connection availability.",
        supporting_evidence_ids=["E1"],
    )

    assert result.supporting_evidence_ids == ["E1"]


def test_diagnostic_check_requires_purpose():
    with pytest.raises(ValidationError):
        DiagnosticCheck(
            check="Check database connectivity.",
            purpose=" ",
        )


def test_valid_remediation(remediation_data):
    result = RemediationSuggestion(
        **remediation_data
    )

    assert result.requires_human_approval is True


def test_remediation_cannot_bypass_approval(
    remediation_data,
):
    remediation_data["requires_human_approval"] = False

    with pytest.raises(ValidationError):
        RemediationSuggestion(**remediation_data)


def test_remediation_requires_condition(
    remediation_data,
):
    remediation_data["required_condition"] = ""

    with pytest.raises(ValidationError):
        RemediationSuggestion(**remediation_data)


def test_remediation_requires_evidence(
    remediation_data,
):
    remediation_data["supporting_evidence_ids"] = []

    with pytest.raises(ValidationError):
        RemediationSuggestion(**remediation_data)


def test_empty_remediation_allowed():
    result = RemediationAgentOutput()

    assert result.suggestions == []


def test_valid_evidence_input():
    result = EvidenceAgentInput(
        incident_description="Database timeout.",
        incident_title="Database incident",
    )

    assert result.incident_title == "Database incident"


def test_empty_incident_description():
    with pytest.raises(ValidationError):
        EvidenceAgentInput(
            incident_description=" "
        )


def test_valid_knowledge_reference():
    result = KnowledgeReference(
        document_id="database_incidents.md",
        text="Check database availability.",
    )

    assert result.document_id == "database_incidents.md"


def test_empty_knowledge_reference():
    with pytest.raises(ValidationError):
        KnowledgeReference(
            document_id="database_incidents.md",
            text="",
        )


def test_valid_diagnosis_input(evidence):
    result = DiagnosisAgentInput(
        evidence=evidence
    )

    assert result.evidence == evidence
    assert result.historical_knowledge == []


def test_valid_remediation_input(evidence, diagnosis):
    result = RemediationAgentInput(
        evidence=evidence,
        diagnosis=diagnosis,
    )

    assert result.evidence == evidence
    assert result.diagnosis == diagnosis


def test_evidence_json_round_trip(evidence):
    serialized = evidence.model_dump_json()

    restored = EvidenceAgentOutput.model_validate_json(
        serialized
    )

    assert restored == evidence