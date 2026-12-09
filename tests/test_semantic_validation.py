"""Tests for lexical remediation guardrails."""

import pytest

from src.agents.semantic_validation import (
    is_diagnostic_only,
    filter_remediation_suggestions,
)

from src.agents.schemas import (
    RemediationAgentOutput,
    RemediationSuggestion,
)


@pytest.mark.parametrize(
    "recommendation",
    [
        "Verify active connection duration.",
        "Inspect database connection release metrics.",
        "Investigate application response latency.",
        "Check network connectivity.",
        "Monitor CPU utilization.",
        "Examine authentication logs.",
        "Diagnose application failures.",
        "Determine the cause of memory exhaustion.",
        "Confirm whether connection leaks exist.",
        "Assess disk utilization.",
        "Analyze failed authentication attempts.",
        "Measure network packet loss.",
        "Collect application error logs.",
        "Identify unavailable services.",
        "Please verify database availability.",
        "VERIFY CONNECTION RELEASE BEHAVIOR.",
        "   Inspect application logs.   ",
        "Review available system metrics.",
        "",
        "   ",
    ],
)
def test_diagnostic_recommendations_rejected(
    recommendation,
):
    assert is_diagnostic_only(recommendation) is True


@pytest.mark.parametrize(
    "recommendation",
    [
        "Correct connection lifecycle management.",
        "Fix confirmed application defects.",
        "Repair the confirmed network fault.",
        "Restore the affected service through approved recovery.",
        "Recover disk space through approved cleanup.",
        "Replace the confirmed faulty component.",
        "Patch the verified software defect.",
        "Optimize confirmed inefficient database queries.",
        "Mitigate the verified resource contention.",
        "Review and optimize connection lifecycle management.",
        "Roll back the confirmed faulty deployment.",
        "CORRECT CONFIRMED CONNECTION LEAKS.",
        "   Repair confirmed application defects.   ",
    ],
)
def test_corrective_recommendations_accepted(
    recommendation,
):
    assert is_diagnostic_only(recommendation) is False


def make_suggestion(
    recommendation,
    evidence_ids=None,
    hypothesis_id="H1",
):
    return RemediationSuggestion(
        recommendation=recommendation,
        required_condition=(
            "Confirm the suspected cause before "
            "considering corrective changes."
        ),
        supporting_evidence_ids=(
            evidence_ids
            if evidence_ids is not None
            else ["E1"]
        ),
        related_hypothesis_id=hypothesis_id,
        requires_human_approval=True,
    )


def test_empty_output_preserved():
    original = RemediationAgentOutput(
        suggestions=[]
    )

    result = filter_remediation_suggestions(original)

    assert isinstance(result, RemediationAgentOutput)
    assert result.suggestions == []


def test_all_diagnostic_suggestions_removed():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Verify database connection behavior."
            ),
            make_suggestion(
                "Inspect application logs."
            ),
        ]
    )

    result = filter_remediation_suggestions(original)

    assert result.suggestions == []


def test_all_corrective_suggestions_preserved():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Correct connection lifecycle management."
            ),
            make_suggestion(
                "Repair confirmed application defects."
            ),
        ]
    )

    result = filter_remediation_suggestions(original)

    assert len(result.suggestions) == 2
    assert result == original


def test_mixed_suggestions_filtered():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Verify connection release behavior."
            ),
            make_suggestion(
                "Correct confirmed connection leaks."
            ),
        ]
    )

    result = filter_remediation_suggestions(original)

    assert len(result.suggestions) == 1

    assert result.suggestions[0].recommendation == (
        "Correct confirmed connection leaks."
    )


def test_evidence_references_preserved():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Correct confirmed connection leaks.",
                evidence_ids=["E1", "E2"],
            )
        ]
    )

    result = filter_remediation_suggestions(original)

    assert result.suggestions[0].supporting_evidence_ids == [
        "E1",
        "E2",
    ]


def test_hypothesis_reference_preserved():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Repair confirmed application defects.",
                hypothesis_id="H2",
            )
        ]
    )

    result = filter_remediation_suggestions(original)

    assert result.suggestions[0].related_hypothesis_id == "H2"


def test_human_approval_preserved():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Correct confirmed connection leaks."
            )
        ]
    )

    result = filter_remediation_suggestions(original)

    assert (
        result.suggestions[0].requires_human_approval
        is True
    )


def test_required_condition_preserved():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Correct confirmed connection leaks."
            )
        ]
    )

    result = filter_remediation_suggestions(original)

    assert (
        result.suggestions[0].required_condition
        == original.suggestions[0].required_condition
    )


def test_original_output_not_modified():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Inspect database logs."
            ),
            make_suggestion(
                "Correct confirmed connection leaks."
            ),
        ]
    )

    snapshot = original.model_dump()

    filter_remediation_suggestions(original)

    assert original.model_dump() == snapshot


def test_filtered_output_is_independent():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Correct confirmed connection leaks."
            )
        ]
    )

    result = filter_remediation_suggestions(original)

    result.suggestions[0].supporting_evidence_ids.append(
        "E2"
    )

    assert (
        original.suggestions[0].supporting_evidence_ids
        == ["E1"]
    )


def test_recommendation_order_preserved():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Correct confirmed connection leaks."
            ),
            make_suggestion(
                "Inspect application logs."
            ),
            make_suggestion(
                "Repair confirmed application defects."
            ),
        ]
    )

    result = filter_remediation_suggestions(original)

    assert [
        suggestion.recommendation
        for suggestion in result.suggestions
    ] == [
        "Correct confirmed connection leaks.",
        "Repair confirmed application defects.",
    ]


def test_live_regression_diagnostic_recommendation():
    recommendation = (
        "Verify active connection duration and "
        "connection release behavior to confirm "
        "if connection pool exhaustion is the root "
        "cause of database connection request timeouts."
    )

    assert is_diagnostic_only(recommendation) is True


@pytest.mark.xfail(
    strict=True,
    reason="Lexical guardrail cannot distinguish "
           "negated corrective actions.",
)
def test_known_limitation_negated_corrective_action():
    assert is_diagnostic_only(
        "Do not correct the connection lifecycle."
    ) is True


@pytest.mark.xfail(
    strict=True,
    reason="Lexical guardrail may reject valid "
           "conditional corrective recommendations.",
)
def test_known_limitation_conditional_corrective_action():
    assert is_diagnostic_only(
        "Verify the connection leak, then correct "
        "connection lifecycle management."
    ) is False