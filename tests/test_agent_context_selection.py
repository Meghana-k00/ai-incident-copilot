"""Behavioural tests for bounded agent context selection."""

import json

import pytest

from unittest.mock import Mock

from src.agents.context_selection import (
    build_budgeted_agent_prompt,
    select_budgeted_agent_prompt,
)

from src.agents.diagnosis_agent import DiagnosisAgent
from src.agents.remediation_agent import RemediationAgent

from src.agents.schemas import (
    DiagnosisAgentInput,
    DiagnosisAgentOutput,
    RemediationAgentInput,
    RemediationAgentOutput,
    EvidenceAgentOutput,
    EvidenceObservation,
    KnowledgeReference,
    DiagnosisMemoryReference,
    RemediationMemoryReference,
    RootCauseHypothesis,
    DiagnosticCheck,
)

from src.llm_client import (
    LLMContextBudgetError,
    OllamaClient,
)


def make_input(agent_type, documents):

    evidence = EvidenceAgentOutput(
        observations=[
            EvidenceObservation(
                evidence_id="E1",
                observation="CPU utilization reached 98 percent.",
                source_excerpt="CPU utilization reached 98 percent.",
            ),
        ],
        evidence_gaps=[
            "Process-level CPU measurements are unavailable.",
        ],
    )

    memory = {
        "historical_reference": "M1",
        "service_name": "application",
        "historical_symptoms": "Earlier CPU contention.",
        "historical_root_cause": "Previously verified workload.",
    }

    if agent_type == "diagnosis":

        return DiagnosisAgentInput(
            evidence=evidence,
            historical_knowledge=documents,
            historical_memories=[
                DiagnosisMemoryReference(**memory),
            ],
        )

    return RemediationAgentInput(
        evidence=evidence,
        diagnosis=DiagnosisAgentOutput(
            hypotheses=[
                RootCauseHypothesis(
                    hypothesis_id="H1",
                    hypothesis="Possible CPU resource contention.",
                    supporting_evidence_ids=["E1"],
                    verification_required="Verify current CPU usage.",
                ),
            ],
            diagnostic_checks=[
                DiagnosticCheck(
                    check="Inspect current CPU measurements.",
                    purpose="Verify resource contention.",
                    supporting_evidence_ids=["E1"],
                ),
            ],
        ),
        historical_knowledge=documents,
        historical_memories=[
            RemediationMemoryReference(
                **memory,
                historical_resolution="Earlier workload adjustment.",
            ),
        ],
    )


def documents():

    return [
        KnowledgeReference(
            document_id=f"document-{index}",
            text=f"Historical diagnostic information {index}.",
        )
        for index in range(1, 4)
    ]


@pytest.mark.parametrize(
    "agent_type",
    ["diagnosis", "remediation"],
)
@pytest.mark.parametrize("retained", [0, 1, 2, 3])
def test_ranked_prefix_and_core_context_preserved(
    agent_type,
    retained,
):

    original = make_input(
        agent_type,
        documents(),
    )

    snapshot = original.model_dump()

    attempted = []

    def builder(candidate):

        assert candidate.evidence == original.evidence

        assert (
            candidate.historical_memories
            == original.historical_memories
        )

        if agent_type == "remediation":
            assert candidate.diagnosis == original.diagnosis

        attempted.append([
            item.document_id
            for item in candidate.historical_knowledge
        ])

        return json.dumps({
            "count": len(candidate.historical_knowledge),
        })

    def validator(prompt):

        if json.loads(prompt)["count"] > retained:
            raise LLMContextBudgetError(
                "Synthetic budget exceeded."
            )

    result = select_budgeted_agent_prompt(
        original,
        build_prompt=builder,
        validate_context_budget=validator,
    )

    assert result.original_document_count == 3
    assert result.retained_document_count == retained
    assert result.excluded_document_count == 3 - retained

    assert attempted[-1] == [
        item.document_id
        for item in original.historical_knowledge[:retained]
    ]

    assert len(attempted) == 4 - retained
    assert original.model_dump() == snapshot


@pytest.mark.parametrize(
    "agent_type",
    ["diagnosis", "remediation"],
)
def test_mandatory_context_failure_is_preserved(agent_type):

    agent_input = make_input(agent_type, documents())

    def rejected(prompt):
        raise LLMContextBudgetError(
            "Mandatory context exceeds the budget."
        )

    with pytest.raises(
        LLMContextBudgetError,
        match="Mandatory context",
    ):

        select_budgeted_agent_prompt(
            agent_input,
            build_prompt=lambda value: "Prompt",
            validate_context_budget=rejected,
        )


def test_non_budget_errors_propagate():

    agent_input = make_input("diagnosis", documents())

    def validator(prompt):
        raise RuntimeError("Unexpected validation failure.")

    with pytest.raises(
        RuntimeError,
        match="Unexpected validation failure",
    ):

        select_budgeted_agent_prompt(
            agent_input,
            build_prompt=lambda value: "Prompt",
            validate_context_budget=validator,
        )


def test_deadline_error_propagates(monkeypatch):

    import src.agents.context_selection as selection

    def expired():
        raise TimeoutError("Execution deadline expired.")

    monkeypatch.setattr(
        selection,
        "remaining_budget",
        expired,
    )

    validator = Mock()

    with pytest.raises(TimeoutError):

        select_budgeted_agent_prompt(
            make_input("diagnosis", documents()),
            build_prompt=lambda value: "Prompt",
            validate_context_budget=validator,
        )

    validator.assert_not_called()


def test_existing_injected_client_contract():

    class GenerationOnlyClient:
        pass

    agent_input = make_input("diagnosis", documents())

    prompt = build_budgeted_agent_prompt(
        agent_input,
        build_prompt=lambda value: "Original test prompt",
        client=GenerationOnlyClient(),
    )

    assert prompt == "Original test prompt"


@pytest.mark.parametrize(
    "agent_type",
    ["diagnosis", "remediation"],
)
def test_actual_agent_integration_with_existing_budget_guard(
    agent_type,
    monkeypatch,
):

    agent_input = make_input(
        agent_type,
        [
            KnowledgeReference(
                document_id="large-historical-document",
                text="Historical information. " * 1500,
            ),
        ],
    )

    snapshot = agent_input.model_dump()

    client = OllamaClient(
        model="qwen2.5:3b",
        num_ctx=8192,
        num_predict=768,
    )

    if agent_type == "diagnosis":

        agent = DiagnosisAgent(client=client)

        response = DiagnosisAgentOutput(
            hypotheses=[],
            diagnostic_checks=[
                DiagnosticCheck(
                    check="Inspect CPU measurements.",
                    purpose="Verify possible resource contention.",
                    supporting_evidence_ids=["E1"],
                ),
            ],
        )

    else:

        agent = RemediationAgent(client=client)

        response = RemediationAgentOutput(
            suggestions=[],
        )

    full_prompt = agent.build_prompt(agent_input)

    with pytest.raises(LLMContextBudgetError):
        client.validate_context_budget(full_prompt)

    captured = []

    def generate_structured(**kwargs):

        prompt = kwargs["prompt"]

        client.validate_context_budget(prompt)

        captured.append(prompt)

        return response

    monkeypatch.setattr(
        client,
        "generate_structured",
        generate_structured,
    )

    result = agent.run(agent_input)

    assert result == response
    assert len(captured) == 1

    assert "large-historical-document" not in captured[0]
    assert "CPU utilization reached 98 percent." in captured[0]
    assert "Earlier CPU contention." in captured[0]

    assert agent_input.model_dump() == snapshot
