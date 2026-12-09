"""Unit tests for cross-agent evidence validation."""

import pytest

from src.agents.schemas import (
    EvidenceAgentInput,
    EvidenceObservation,
    EvidenceAgentOutput,
    RootCauseHypothesis,
    DiagnosticCheck,
    DiagnosisAgentOutput,
    RemediationSuggestion,
    RemediationAgentOutput,
)

from src.agents.validation import (
    validate_evidence_grounding,
    validate_diagnosis_references,
    validate_remediation_references,
)


@pytest.fixture
def agent_input():
    return EvidenceAgentInput(
        incident_title="Database incident",
        incident_description=(
            "Database connection timeout reported. "
            "Application response latency increased."
        ),
    )


@pytest.fixture
def evidence():
    return EvidenceAgentOutput(
        observations=[
            EvidenceObservation(
                evidence_id="E1",
                observation="Database timeout reported.",
                source_excerpt="Database connection timeout",
            ),
            EvidenceObservation(
                evidence_id="E2",
                observation="Application latency increased.",
                source_excerpt=(
                    "Application response latency increased"
                ),
            ),
        ],
        evidence_gaps=["Database metrics unavailable."],
    )


@pytest.fixture
def diagnosis():
    return DiagnosisAgentOutput(
        hypotheses=[
            RootCauseHypothesis(
                hypothesis_id="H1",
                hypothesis="Possible connection issue.",
                supporting_evidence_ids=["E1"],
                verification_required="Check connectivity.",
            )
        ],
        diagnostic_checks=[
            DiagnosticCheck(
                check="Check database connectivity.",
                purpose="Verify connection availability.",
                supporting_evidence_ids=["E1"],
            )
        ],
    )


@pytest.fixture
def remediation():
    return RemediationAgentOutput(
        suggestions=[
            RemediationSuggestion(
                recommendation="Correct connection settings.",
                required_condition=(
                    "Incorrect connection settings verified."
                ),
                supporting_evidence_ids=["E1"],
                related_hypothesis_id="H1",
                requires_human_approval=True,
            )
        ]
    )


def test_valid_evidence_grounding(agent_input, evidence):
    validate_evidence_grounding(agent_input, evidence)


def test_case_insensitive_grounding(agent_input, evidence):
    evidence.observations[0].source_excerpt = (
        "DATABASE CONNECTION TIMEOUT"
    )

    validate_evidence_grounding(agent_input, evidence)


def test_whitespace_normalization(agent_input, evidence):
    evidence.observations[0].source_excerpt = (
        "Database   connection\n timeout"
    )

    validate_evidence_grounding(agent_input, evidence)


def test_title_grounding(agent_input, evidence):
    evidence.observations[0].source_excerpt = (
        "Database incident"
    )

    validate_evidence_grounding(agent_input, evidence)


def test_fabricated_excerpt_rejected(agent_input, evidence):
    evidence.observations[0].source_excerpt = (
        "Database server crashed"
    )

    with pytest.raises(
        ValueError,
        match="unsupported source excerpt",
    ):
        validate_evidence_grounding(agent_input, evidence)


def test_historical_only_excerpt_rejected(
    agent_input, evidence
):
    evidence.observations[0].source_excerpt = (
        "Connection pool exhaustion confirmed"
    )

    with pytest.raises(
        ValueError,
        match="unsupported source excerpt",
    ):
        validate_evidence_grounding(agent_input, evidence)


def test_empty_observations_allowed(agent_input):
    evidence = EvidenceAgentOutput(
        evidence_gaps=["Insufficient information."]
    )

    validate_evidence_grounding(agent_input, evidence)


def test_valid_diagnosis_references(evidence, diagnosis):
    validate_diagnosis_references(evidence, diagnosis)


def test_unknown_hypothesis_evidence_rejected(
    evidence, diagnosis
):
    diagnosis.hypotheses[0].supporting_evidence_ids = [
        "E99"
    ]

    with pytest.raises(
        ValueError,
        match="references unknown evidence",
    ):
        validate_diagnosis_references(evidence, diagnosis)


def test_mixed_valid_and_invalid_evidence(
    evidence, diagnosis
):
    diagnosis.hypotheses[0].supporting_evidence_ids = [
        "E1", "E99"
    ]

    with pytest.raises(
        ValueError,
        match="references unknown evidence",
    ):
        validate_diagnosis_references(evidence, diagnosis)


def test_unknown_diagnostic_evidence_rejected(
    evidence, diagnosis
):
    diagnosis.diagnostic_checks[0].supporting_evidence_ids = [
        "E99"
    ]

    with pytest.raises(
        ValueError,
        match="Diagnostic check references unknown evidence",
    ):
        validate_diagnosis_references(evidence, diagnosis)


def test_diagnostic_check_without_reference(
    evidence, diagnosis
):
    diagnosis.diagnostic_checks[0].supporting_evidence_ids = []

    validate_diagnosis_references(evidence, diagnosis)


def test_empty_diagnosis_allowed(evidence):
    validate_diagnosis_references(
        evidence,
        DiagnosisAgentOutput(),
    )


def test_hypothesis_without_available_evidence(diagnosis):
    evidence = EvidenceAgentOutput(
        evidence_gaps=["No technical evidence available."]
    )

    with pytest.raises(
        ValueError,
        match="references unknown evidence",
    ):
        validate_diagnosis_references(evidence, diagnosis)


def test_valid_remediation_references(
    evidence, diagnosis, remediation
):
    validate_remediation_references(
        evidence, diagnosis, remediation
    )


def test_unknown_remediation_hypothesis_rejected(
    evidence, diagnosis, remediation
):
    remediation.suggestions[0].related_hypothesis_id = (
        "H99"
    )

    with pytest.raises(
        ValueError,
        match="unknown hypothesis",
    ):
        validate_remediation_references(
            evidence, diagnosis, remediation
        )


def test_unknown_remediation_evidence_rejected(
    evidence, diagnosis, remediation
):
    remediation.suggestions[0].supporting_evidence_ids = [
        "E99"
    ]

    with pytest.raises(
        ValueError,
        match="unknown evidence",
    ):
        validate_remediation_references(
            evidence, diagnosis, remediation
        )


def test_unrelated_remediation_evidence_rejected(
    evidence, diagnosis, remediation
):
    remediation.suggestions[0].supporting_evidence_ids = [
        "E2"
    ]

    with pytest.raises(
        ValueError,
        match="supporting its related hypothesis",
    ):
        validate_remediation_references(
            evidence, diagnosis, remediation
        )


def test_multiple_remediation_evidence_references(
    evidence, diagnosis, remediation
):
    remediation.suggestions[0].supporting_evidence_ids = [
        "E1", "E2"
    ]

    validate_remediation_references(
        evidence, diagnosis, remediation
    )


def test_remediation_without_hypotheses_rejected(
    evidence, remediation
):
    with pytest.raises(
        ValueError,
        match="unknown hypothesis",
    ):
        validate_remediation_references(
            evidence,
            DiagnosisAgentOutput(),
            remediation,
        )


def test_empty_remediation_allowed(evidence, diagnosis):
    validate_remediation_references(
        evidence,
        diagnosis,
        RemediationAgentOutput(),
    )


def test_invalid_diagnosis_blocks_remediation(
    evidence, diagnosis, remediation
):
    diagnosis.hypotheses[0].supporting_evidence_ids = [
        "E99"
    ]

    with pytest.raises(
        ValueError,
        match="references unknown evidence",
    ):
        validate_remediation_references(
            evidence, diagnosis, remediation
        )


def test_empty_agent_outputs_allowed():
    evidence = EvidenceAgentOutput(
        evidence_gaps=["Insufficient information."]
    )

    diagnosis = DiagnosisAgentOutput()
    remediation = RemediationAgentOutput()

    validate_diagnosis_references(evidence, diagnosis)

    validate_remediation_references(
        evidence, diagnosis, remediation
    )