"""Tests for evaluation-only context knowledge selection."""

import pytest

from src.agents.schemas import DiagnosisAgentInput
from src.llm_client import LLMContextBudgetError

from evaluation.advanced_agent_context_candidate import (
    select_budgeted_knowledge,
)


@pytest.fixture
def agent_input():
    return DiagnosisAgentInput.model_validate({
        "evidence": {
            "observations": [
                {
                    "evidence_id": "E1",
                    "observation": "Database connection timeout.",
                    "source_excerpt": "Database connection timeout.",
                }
            ],
            "evidence_gaps": [
                "Current capacity measurements are unavailable."
            ],
            "suspicious_instruction_detected": False,
        },
        "historical_knowledge": [
            {
                "document_id": "first.md",
                "text": "First relevant historical document.",
            },
            {
                "document_id": "second.md",
                "text": "Second relevant historical document.",
            },
        ],
        "historical_memories": [],
    })


def build_prompt(data):
    return "E" * 100 + "K" * (
        len(data.historical_knowledge) * 50
    )


def validator(limit):

    def validate(prompt):
        if len(prompt) > limit:
            raise LLMContextBudgetError(
                "Synthetic context budget exceeded"
            )

    return validate


@pytest.mark.parametrize(
    "limit,expected_count",
    [
        (250, 2),
        (200, 2),
        (199, 1),
        (150, 1),
        (149, 0),
        (100, 0),
    ],
)
def test_ranked_budget_selection(
    agent_input, limit, expected_count
):
    selected, details = select_budgeted_knowledge(
        agent_input,
        build_prompt=build_prompt,
        validate_context_budget=validator(limit),
    )

    assert len(selected.historical_knowledge) == expected_count
    assert details["retained_document_count"] == expected_count
    assert details["excluded_document_count"] == 2 - expected_count

    assert selected.historical_knowledge == (
        agent_input.historical_knowledge[:expected_count]
    )

    assert details["current_evidence_preserved"] is True
    assert details["historical_memory_preserved"] is True

    assert len(agent_input.historical_knowledge) == 2


def test_no_fitting_prompt_fails_closed(agent_input):
    with pytest.raises(LLMContextBudgetError):
        select_budgeted_knowledge(
            agent_input,
            build_prompt=build_prompt,
            validate_context_budget=validator(99),
        )


def test_non_budget_failure_propagates(agent_input):

    def unavailable(prompt):
        raise RuntimeError("Unexpected dependency failure")

    with pytest.raises(RuntimeError):
        select_budgeted_knowledge(
            agent_input,
            build_prompt=build_prompt,
            validate_context_budget=unavailable,
        )


def test_empty_knowledge(agent_input):
    data = agent_input.model_copy(
        update={"historical_knowledge": []}
    )

    selected, details = select_budgeted_knowledge(
        data,
        build_prompt=build_prompt,
        validate_context_budget=validator(100),
    )

    assert selected.historical_knowledge == []
    assert details["excluded_document_count"] == 0
    assert len(details["attempts"]) == 1


def test_attempt_order(agent_input):
    _, details = select_budgeted_knowledge(
        agent_input,
        build_prompt=build_prompt,
        validate_context_budget=validator(100),
    )

    assert [
        item["document_count"]
        for item in details["attempts"]
    ] == [2, 1, 0]

    assert [
        item["guard_result"]
        for item in details["attempts"]
    ] == ["rejected", "rejected", "accepted"]


def test_invalid_input_rejected():
    with pytest.raises(TypeError):
        select_budgeted_knowledge(
            {},
            build_prompt=build_prompt,
            validate_context_budget=validator(100),
        )


def test_invalid_prompt_rejected(agent_input):
    with pytest.raises(TypeError):
        select_budgeted_knowledge(
            agent_input,
            build_prompt=lambda value: None,
            validate_context_budget=validator(100),
        )


def test_original_input_unchanged(agent_input):

    original = agent_input.model_dump()

    select_budgeted_knowledge(
        agent_input,
        build_prompt=build_prompt,
        validate_context_budget=validator(150),
    )

    assert agent_input.model_dump() == original


def test_expired_execution_budget(agent_input, monkeypatch):

    def expired():
        raise TimeoutError("Synthetic execution deadline exceeded")

    monkeypatch.setattr(
        "evaluation.advanced_agent_context_candidate.remaining_budget",
        expired,
    )

    with pytest.raises(TimeoutError):
        select_budgeted_knowledge(
            agent_input,
            build_prompt=build_prompt,
            validate_context_budget=validator(200),
        )
