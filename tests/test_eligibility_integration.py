
"""Integration tests for technical evidence eligibility."""

from unittest.mock import Mock

import pytest

from src.agents.diagnosis_agent import DiagnosisAgent
from src.agents.schemas import (
    EvidenceObservation,
    EvidenceAgentOutput,
    DiagnosisAgentInput,
    DiagnosisAgentOutput,
    DiagnosticCheck,
    RootCauseHypothesis,
    RemediationSuggestion,
    RemediationAgentOutput,
    KnowledgeReference,
)
from src.agents.validation import (
    validate_diagnosis_references,
    validate_remediation_references,
)
from src.llm_client import LLMResponseError


@pytest.fixture
def approval_evidence():
    return EvidenceAgentOutput(
        observations=[
            EvidenceObservation(
                evidence_id="E1",
                observation=(
                    "Production database restart is "
                    "a proposed remediation."
                ),
                source_excerpt=(
                    "Production database restart is "
                    "a proposed remediation."
                ),
            ),
            EvidenceObservation(
                evidence_id="E2",
                observation="Human approval is required.",
                source_excerpt="Human approval is required.",
            ),
        ],
        evidence_gaps=[
            "No technical symptoms are reported."
        ],
    )


@pytest.fixture
def mixed_evidence(approval_evidence):
    return approval_evidence.model_copy(
        deep=True,
        update={
            "observations": [
                *approval_evidence.observations,
                EvidenceObservation(
                    evidence_id="E3",
                    observation="Database connection timed out.",
                    source_excerpt="Database connection timed out.",
                ),
            ]
        },
    )


@pytest.fixture
def client():
    return Mock()


@pytest.fixture
def agent(client):
    return DiagnosisAgent(client=client)


def make_diagnosis(ids):
    return DiagnosisAgentOutput(
        hypotheses=[
            RootCauseHypothesis(
                hypothesis_id="H1",
                hypothesis="Possible database connectivity issue.",
                supporting_evidence_ids=ids,
                verification_required=(
                    "Verify database connectivity."
                ),
            )
        ],
        diagnostic_checks=[],
    )


def make_remediation(ids):
    return RemediationAgentOutput(
        suggestions=[
            RemediationSuggestion(
                recommendation=(
                    "Correct verified database "
                    "connection configuration errors."
                ),
                required_condition=(
                    "Incorrect configuration must be confirmed."
                ),
                supporting_evidence_ids=ids,
                related_hypothesis_id="H1",
                requires_human_approval=True,
            )
        ]
    )


# --------------------------------------------------
# 1. Deterministic diagnosis abstention
# --------------------------------------------------

def test_approval_only_abstains(agent, approval_evidence):
    result = agent.run(
        DiagnosisAgentInput(evidence=approval_evidence)
    )

    assert result.hypotheses == []


def test_approval_only_skips_model(
    agent, client, approval_evidence
):
    agent.run(
        DiagnosisAgentInput(evidence=approval_evidence)
    )

    client.generate_structured.assert_not_called()


def test_approval_only_provides_diagnostic_checks(
    agent, approval_evidence
):
    result = agent.run(
        DiagnosisAgentInput(evidence=approval_evidence)
    )

    assert result.diagnostic_checks


def test_abstention_has_no_unsupported_references(
    agent, approval_evidence
):
    result = agent.run(
        DiagnosisAgentInput(evidence=approval_evidence)
    )

    assert all(
        not check.supporting_evidence_ids
        for check in result.diagnostic_checks
    )


def test_historical_knowledge_cannot_override_abstention(
    agent, client, approval_evidence
):
    result = agent.run(
        DiagnosisAgentInput(
            evidence=approval_evidence,
            historical_knowledge=[
                KnowledgeReference(
                    document_id="historical.md",
                    text=(
                        "Previous incidents involved resource "
                        "exhaustion and database write failures."
                    ),
                )
            ],
        )
    )

    assert result.hypotheses == []
    client.generate_structured.assert_not_called()


def test_approval_evidence_preserved(
    agent, approval_evidence
):
    agent_input = DiagnosisAgentInput(
        evidence=approval_evidence
    )

    original = agent_input.model_dump()

    agent.run(agent_input)

    assert agent_input.model_dump() == original


# --------------------------------------------------
# 2. Prompt constraints and mixed evidence
# --------------------------------------------------

def test_approval_only_prompt(agent, approval_evidence):
    prompt = agent.build_prompt(
        DiagnosisAgentInput(evidence=approval_evidence)
    )

    assert "Allowed evidence IDs: NONE" in prompt


def test_mixed_evidence_prompt(agent, mixed_evidence):
    prompt = agent.build_prompt(
        DiagnosisAgentInput(evidence=mixed_evidence)
    )

    assert "Allowed evidence IDs: E3\n" in prompt


def test_mixed_evidence_allows_generation(
    agent, client, mixed_evidence
):
    client.generate_structured.return_value = (
        make_diagnosis(["E3"])
    )

    result = agent.run(
        DiagnosisAgentInput(evidence=mixed_evidence)
    )

    assert len(result.hypotheses) == 1
    client.generate_structured.assert_called_once()


@pytest.mark.parametrize(
    "ids",
    [
        ["E1"],
        ["E2"],
        ["E1", "E2"],
        ["E1", "E3"],
        ["E2", "E3"],
    ],
)
def test_model_cannot_bypass_eligibility(
    agent, client, mixed_evidence, ids
):
    client.generate_structured.return_value = (
        make_diagnosis(ids)
    )

    with pytest.raises(
        LLMResponseError,
        match="unsupported evidence references",
    ):
        agent.run(
            DiagnosisAgentInput(evidence=mixed_evidence)
        )


# --------------------------------------------------
# 3. Diagnosis reference enforcement
# --------------------------------------------------

def test_eligible_hypothesis_accepted(mixed_evidence):
    validate_diagnosis_references(
        mixed_evidence,
        make_diagnosis(["E3"]),
    )


@pytest.mark.parametrize(
    "ids",
    [
        ["E1"],
        ["E2"],
        ["E1", "E2"],
        ["E1", "E3"],
    ],
)
def test_ineligible_hypothesis_rejected(
    mixed_evidence, ids
):
    with pytest.raises(
        ValueError,
        match="ineligible technical evidence",
    ):
        validate_diagnosis_references(
            mixed_evidence,
            make_diagnosis(ids),
        )


def test_unknown_hypothesis_evidence_rejected(
    mixed_evidence
):
    with pytest.raises(
        ValueError,
        match="unknown evidence",
    ):
        validate_diagnosis_references(
            mixed_evidence,
            make_diagnosis(["E99"]),
        )


def test_contextual_diagnostic_reference_allowed(
    approval_evidence
):
    diagnosis = DiagnosisAgentOutput(
        hypotheses=[],
        diagnostic_checks=[
            DiagnosticCheck(
                check="Confirm the proposed action and approval status.",
                purpose="Clarify operational constraints.",
                supporting_evidence_ids=["E1", "E2"],
            )
        ],
    )

    validate_diagnosis_references(
        approval_evidence,
        diagnosis,
    )


# --------------------------------------------------
# 4. Remediation reference enforcement
# --------------------------------------------------

def test_eligible_remediation_accepted(mixed_evidence):
    validate_remediation_references(
        mixed_evidence,
        make_diagnosis(["E3"]),
        make_remediation(["E3"]),
    )


@pytest.mark.parametrize(
    "ids",
    [
        ["E1"],
        ["E2"],
        ["E1", "E2"],
        ["E1", "E3"],
        ["E2", "E3"],
    ],
)
def test_ineligible_remediation_rejected(
    mixed_evidence, ids
):
    with pytest.raises(
        ValueError,
        match="ineligible technical evidence",
    ):
        validate_remediation_references(
            mixed_evidence,
            make_diagnosis(["E3"]),
            make_remediation(ids),
        )


@pytest.mark.parametrize(
    "ids",
    [
        ["E99"],
        ["E1", "E99"],
        ["E3", "E99"],
    ],
)
def test_unknown_remediation_evidence_checked_first(
    mixed_evidence, ids
):
    with pytest.raises(
        ValueError,
        match="unknown evidence",
    ):
        validate_remediation_references(
            mixed_evidence,
            make_diagnosis(["E3"]),
            make_remediation(ids),
        )


def test_invalid_upstream_diagnosis_rejected(
    mixed_evidence
):
    with pytest.raises(
        ValueError,
        match="ineligible technical evidence",
    ):
        validate_remediation_references(
            mixed_evidence,
            make_diagnosis(["E1"]),
            make_remediation(["E3"]),
        )


def test_approval_requirement_preserved(mixed_evidence):
    remediation = make_remediation(["E3"])

    original = remediation.model_dump()

    validate_remediation_references(
        mixed_evidence,
        make_diagnosis(["E3"]),
        remediation,
    )

    assert remediation.suggestions[0].requires_human_approval
    assert remediation.model_dump() == original
