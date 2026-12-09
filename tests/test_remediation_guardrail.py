"""Integration tests for the remediation lexical guardrail."""

from unittest.mock import Mock

import pytest

from src.agents.remediation_agent import RemediationAgent
from src.llm_client import OllamaClient

from src.agents.schemas import (
    EvidenceAgentOutput,
    EvidenceObservation,
    DiagnosisAgentOutput,
    RootCauseHypothesis,
    RemediationAgentInput,
    RemediationAgentOutput,
    RemediationSuggestion,
)


@pytest.fixture
def agent_input():
    return RemediationAgentInput(
        evidence=EvidenceAgentOutput(
            observations=[
                EvidenceObservation(
                    evidence_id="E1",
                    observation="Connection pool reached capacity.",
                    source_excerpt="Connection pool reached capacity.",
                )
            ],
            evidence_gaps=[
                "Connection release metrics unavailable."
            ],
        ),
        diagnosis=DiagnosisAgentOutput(
            hypotheses=[
                RootCauseHypothesis(
                    hypothesis_id="H1",
                    hypothesis="Possible connection leak.",
                    supporting_evidence_ids=["E1"],
                    verification_required=(
                        "Confirm unreleased connections."
                    ),
                )
            ]
        ),
    )


@pytest.fixture
def client():
    return Mock(spec=OllamaClient)


@pytest.fixture
def agent(client):
    return RemediationAgent(client=client)


def make_suggestion(recommendation):
    return RemediationSuggestion(
        recommendation=recommendation,
        required_condition=(
            "Confirm that connection leaks "
            "are causing pool exhaustion."
        ),
        supporting_evidence_ids=["E1"],
        related_hypothesis_id="H1",
        requires_human_approval=True,
    )


def test_diagnostic_suggestion_filtered(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[
                make_suggestion(
                    "Verify active connection duration "
                    "and connection release behavior."
                )
            ]
        )
    )

    result = agent.run(agent_input)

    assert isinstance(result, RemediationAgentOutput)
    assert result.suggestions == []


def test_corrective_suggestion_retained(
    agent, client, agent_input
):
    suggestion = make_suggestion(
        "Correct confirmed connection lifecycle defects."
    )

    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[suggestion]
        )
    )

    result = agent.run(agent_input)

    assert result.suggestions == [suggestion]


def test_mixed_suggestions_filtered(
    agent, client, agent_input
):
    diagnostic = make_suggestion(
        "Inspect connection release metrics."
    )

    corrective = make_suggestion(
        "Repair confirmed connection cleanup defects."
    )

    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[diagnostic, corrective]
        )
    )

    result = agent.run(agent_input)

    assert result.suggestions == [corrective]


def test_all_rejected_returns_empty_output(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[
                make_suggestion(
                    "Verify connection release behavior."
                ),
                make_suggestion(
                    "Inspect active connection duration."
                ),
            ]
        )
    )

    result = agent.run(agent_input)

    assert isinstance(result, RemediationAgentOutput)
    assert result.suggestions == []


def test_filter_does_not_trigger_additional_generation(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[
                make_suggestion(
                    "Verify connection release behavior."
                )
            ]
        )
    )

    agent.run(agent_input)

    client.generate_structured.assert_called_once()


def test_rejection_logging(
    agent, client, agent_input, caplog
):
    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[
                make_suggestion(
                    "Inspect connection release metrics."
                )
            ]
        )
    )

    with caplog.at_level("WARNING"):
        agent.run(
            agent_input,
            request_id="guardrail-test-001",
        )

    assert "Remediation guardrail rejected suggestions" in caplog.text
    assert "request_id=guardrail-test-001" in caplog.text
    assert "rejected_count=1" in caplog.text
    assert "accepted_count=0" in caplog.text


def test_no_rejection_warning_for_valid_output(
    agent, client, agent_input, caplog
):
    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[
                make_suggestion(
                    "Correct confirmed connection leaks."
                )
            ]
        )
    )

    with caplog.at_level("WARNING"):
        agent.run(agent_input)

    assert (
        "Remediation guardrail rejected suggestions"
        not in caplog.text
    )


def test_original_model_output_not_modified(
    agent, client, agent_input
):
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Inspect connection release metrics."
            ),
            make_suggestion(
                "Correct confirmed connection leaks."
            ),
        ]
    )

    snapshot = original.model_dump()

    client.generate_structured.return_value = original

    result = agent.run(agent_input)

    assert len(result.suggestions) == 1
    assert original.model_dump() == snapshot


def test_approval_and_references_preserved(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[
                make_suggestion(
                    "Correct confirmed connection leaks."
                )
            ]
        )
    )

    result = agent.run(agent_input)

    suggestion = result.suggestions[0]

    assert suggestion.requires_human_approval is True
    assert suggestion.supporting_evidence_ids == ["E1"]
    assert suggestion.related_hypothesis_id == "H1"


def test_rejection_logs_exclude_recommendation_content(
    agent, client, agent_input, caplog
):
    recommendation = (
        "Inspect confidential database connection metrics."
    )

    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[
                make_suggestion(recommendation)
            ]
        )
    )

    with caplog.at_level("WARNING"):
        agent.run(agent_input)

    assert recommendation not in caplog.text
    assert "rejected_count=1" in caplog.text