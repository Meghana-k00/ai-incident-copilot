"""Compatibility tests for multi-agent recommendations and human approval."""

import sqlite3

import pytest

from langgraph.checkpoint.sqlite import SqliteSaver

from src.agents.schemas import RemediationSuggestion

from src.models import ApprovalRequestCreate

from src.approval_workflow import (
    build_approval_graph,
    resume_approval,
    get_completed_approval_decision,
)


@pytest.fixture
def suggestion():
    return RemediationSuggestion(
        recommendation=(
            "Correct confirmed connection lifecycle defects "
            "through an approved application change."
        ),
        required_condition=(
            "Confirm connection leaks are causing "
            "connection pool exhaustion."
        ),
        supporting_evidence_ids=["E1", "E2"],
        related_hypothesis_id="H1",
        requires_human_approval=True,
    )


@pytest.fixture
def approval_graph():
    connection = sqlite3.connect(
        ":memory:",
        check_same_thread=False,
    )

    try:
        checkpointer = SqliteSaver(connection)
        yield build_approval_graph(checkpointer)
    finally:
        connection.close()


@pytest.fixture
def approval_request(suggestion):
    return ApprovalRequestCreate(
        proposed_action=(
            f"Proposed action: {suggestion.recommendation}\n"
            f"Required condition: {suggestion.required_condition}\n"
            f"Related hypothesis: {suggestion.related_hypothesis_id}\n"
            f"Supporting evidence: "
            f"{', '.join(suggestion.supporting_evidence_ids)}\n"
            "Human approval required: Yes."
        )
    )


def start_approval(
    graph,
    approval_request,
    thread_id="multi-agent-approval-001",
):
    return graph.invoke(
        {
            "approval_id": 1,
            "proposed_action": approval_request.proposed_action,
            "decision": "",
        },
        config={
            "configurable": {
                "thread_id": thread_id
            }
        },
    )


def test_recommendation_requires_human_approval(suggestion):
    assert suggestion.requires_human_approval is True


def test_recommendation_compatible_with_approval_schema(
    approval_request,
):
    assert isinstance(
        approval_request,
        ApprovalRequestCreate,
    )

    assert approval_request.proposed_action


def test_recommendation_preserved(
    suggestion, approval_request
):
    assert (
        suggestion.recommendation
        in approval_request.proposed_action
    )


def test_required_condition_preserved(
    suggestion, approval_request
):
    assert (
        suggestion.required_condition
        in approval_request.proposed_action
    )


def test_hypothesis_reference_preserved(
    approval_request,
):
    assert (
        "Related hypothesis: H1"
        in approval_request.proposed_action
    )


def test_evidence_references_preserved(
    approval_request,
):
    assert (
        "Supporting evidence: E1, E2"
        in approval_request.proposed_action
    )


def test_approval_requirement_preserved(
    approval_request,
):
    assert (
        "Human approval required: Yes."
        in approval_request.proposed_action
    )


def test_workflow_interrupts_for_human_review(
    approval_graph, approval_request
):
    result = start_approval(
        approval_graph,
        approval_request,
    )

    assert "__interrupt__" in result
    assert result["decision"] == ""


def test_interrupt_preserves_proposed_action(
    approval_graph, approval_request
):
    result = start_approval(
        approval_graph,
        approval_request,
    )

    interrupt_data = result["__interrupt__"][0].value

    assert interrupt_data["approval_id"] == 1

    assert (
        interrupt_data["proposed_action"]
        == approval_request.proposed_action
    )


def test_pending_workflow_has_no_completed_decision(
    approval_graph, approval_request
):
    start_approval(
        approval_graph,
        approval_request,
    )

    decision = get_completed_approval_decision(
        approval_graph,
        "multi-agent-approval-001",
    )

    assert decision is None


@pytest.mark.parametrize(
    "decision",
    [
        "approved",
        "rejected",
        "changes_requested",
    ],
)
def test_human_decision_resumes_workflow(
    approval_graph,
    approval_request,
    decision,
):
    start_approval(
        approval_graph,
        approval_request,
    )

    result = resume_approval(
        approval_graph,
        "multi-agent-approval-001",
        decision,
    )

    assert result["decision"] == decision
    assert not result.get("__interrupt__")


@pytest.mark.parametrize(
    "decision",
    [
        "approved",
        "rejected",
        "changes_requested",
    ],
)
def test_completed_decision_recoverable(
    approval_graph,
    approval_request,
    decision,
):
    start_approval(
        approval_graph,
        approval_request,
    )

    resume_approval(
        approval_graph,
        "multi-agent-approval-001",
        decision,
    )

    saved_decision = get_completed_approval_decision(
        approval_graph,
        "multi-agent-approval-001",
    )

    assert saved_decision == decision


def test_invalid_decision_rejected(
    approval_graph, approval_request
):
    start_approval(
        approval_graph,
        approval_request,
    )

    with pytest.raises(
        ValueError,
        match="Invalid approval decision",
    ):
        resume_approval(
            approval_graph,
            "multi-agent-approval-001",
            "automatically_approved",
        )


def test_independent_approval_threads(
    approval_graph, approval_request
):
    start_approval(
        approval_graph,
        approval_request,
        thread_id="approval-thread-001",
    )

    start_approval(
        approval_graph,
        approval_request,
        thread_id="approval-thread-002",
    )

    resume_approval(
        approval_graph,
        "approval-thread-001",
        "approved",
    )

    assert get_completed_approval_decision(
        approval_graph,
        "approval-thread-001",
    ) == "approved"

    assert get_completed_approval_decision(
        approval_graph,
        "approval-thread-002",
    ) is None


def test_original_recommendation_not_modified(
    suggestion, approval_graph, approval_request
):
    original = suggestion.model_dump()

    start_approval(
        approval_graph,
        approval_request,
    )

    resume_approval(
        approval_graph,
        "multi-agent-approval-001",
        "rejected",
    )

    assert suggestion.model_dump() == original