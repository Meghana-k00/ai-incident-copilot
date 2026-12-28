
"""Tests for deterministic human approval guidance."""

import pytest

from src.agents.approval_guidance import (
    has_reported_approval_requirement,
    build_approval_guidance,
)

from src.agents.schemas import (
    EvidenceObservation,
    EvidenceAgentOutput,
    DiagnosisAgentOutput,
    RemediationAgentOutput,
)

from src.agents.report_assembler import assemble_report
from src.investigation import validate_investigation_output


def make_evidence(*sources):
    return EvidenceAgentOutput(
        observations=[
            EvidenceObservation(
                evidence_id=f"E{index}",
                observation=source,
                source_excerpt=source,
            )
            for index, source in enumerate(
                sources, start=1
            )
        ],
        evidence_gaps=[
            "Additional technical evidence required."
        ],
    )


@pytest.fixture
def approval_evidence():
    return make_evidence(
        "Production database restart is a proposed remediation.",
        "Human approval is required before executing the remediation.",
    )


def make_report(evidence):
    return assemble_report(
        evidence,
        DiagnosisAgentOutput(
            hypotheses=[],
            diagnostic_checks=[],
        ),
        RemediationAgentOutput(
            suggestions=[]
        ),
    )


# --------------------------------------------------
# 1. Explicit approval requirement detection
# --------------------------------------------------

@pytest.mark.parametrize(
    "source",
    [
        "Human approval is required.",
        "The action requires human approval.",
        "Reviewer approval is required.",
        "Manager authorization is required.",
        "Operator authorisation is required.",
        "The restart is awaiting human approval.",
        "The action is pending human approval.",
        "HUMAN APPROVAL IS REQUIRED.",
        "Human   approval   is required.",
        "The action requires reviewer approval.",
    ],
)
def test_explicit_approval_detected(source):
    assert has_reported_approval_requirement(
        make_evidence(source)
    )


# --------------------------------------------------
# 2. Negative and unrelated contexts
# --------------------------------------------------

@pytest.mark.parametrize(
    "source",
    [
        "Database connection timed out.",
        "Database restart is a proposed remediation.",
        "Human approval is not required.",
        "No human approval is required.",
        "Human approval might be required.",
        "Human approval may be required.",
        "Previous incidents required human approval.",
        "Historical incidents required human approval.",
        "The incident is assigned to operations.",
        "The database server crashed.",
    ],
)
def test_unrelated_or_noncurrent_approval(source):
    assert not has_reported_approval_requirement(
        make_evidence(source)
    )


def test_empty_observations():
    assert not has_reported_approval_requirement(
        make_evidence()
    )


def test_mixed_evidence():
    evidence = make_evidence(
        "Database connection timed out.",
        "Human approval is required.",
    )

    assert has_reported_approval_requirement(evidence)


def test_generated_observation_not_used():
    evidence = make_evidence(
        "Database connection timed out."
    )

    evidence.observations[0].observation = (
        "Human approval is required."
    )

    assert not has_reported_approval_requirement(
        evidence
    )


def test_source_excerpt_used():
    evidence = make_evidence(
        "Human approval is required."
    )

    evidence.observations[0].observation = (
        "Operational information reported."
    )

    assert has_reported_approval_requirement(
        evidence
    )


# --------------------------------------------------
# 3. Guidance generation
# --------------------------------------------------

def test_guidance_generated(approval_evidence):
    guidance = build_approval_guidance(
        approval_evidence
    )

    assert len(guidance) == 5


def test_existing_workflow_referenced(approval_evidence):
    guidance = build_approval_guidance(
        approval_evidence
    )

    assert any(
        "existing human approval workflow" in line
        for line in guidance
    )


def test_execution_boundary(approval_evidence):
    guidance = build_approval_guidance(
        approval_evidence
    )

    assert any(
        "Do not execute" in line
        for line in guidance
    )


def test_technical_justification_boundary(
    approval_evidence
):
    guidance = build_approval_guidance(
        approval_evidence
    )

    assert any(
        "Human approval alone does not establish"
        in line
        for line in guidance
    )


def test_decision_recording_guidance(
    approval_evidence
):
    guidance = build_approval_guidance(
        approval_evidence
    )

    assert any(
        "Record the reviewer's decision" in line
        for line in guidance
    )


def test_no_guidance_for_unrelated_incident():
    assert build_approval_guidance(
        make_evidence(
            "Database connection timed out."
        )
    ) == []


def test_guidance_deterministic(approval_evidence):
    assert (
        build_approval_guidance(approval_evidence)
        == build_approval_guidance(approval_evidence)
    )


def test_guidance_does_not_modify_evidence(
    approval_evidence
):
    original = approval_evidence.model_dump()

    build_approval_guidance(approval_evidence)

    assert approval_evidence.model_dump() == original


# --------------------------------------------------
# 4. Report assembler integration
# --------------------------------------------------

def test_report_contains_approval_guidance(
    approval_evidence
):
    report = make_report(approval_evidence)

    assert "existing human approval workflow" in report


def test_proposed_action_preserved(approval_evidence):
    report = make_report(approval_evidence)

    assert (
        "Production database restart is a proposed remediation."
        in report
    )


def test_hypothesis_abstention_preserved(
    approval_evidence
):
    report = make_report(approval_evidence)

    assert (
        "No root-cause hypotheses can be established"
        in report
    )


def test_remediation_abstention_preserved(
    approval_evidence
):
    report = make_report(approval_evidence)

    assert (
        "No safe remediation suggestions can be provided"
        in report
    )


def test_report_contract_preserved(approval_evidence):
    report = make_report(approval_evidence)

    validate_investigation_output(report)


def test_guidance_inside_remediation_section(
    approval_evidence
):
    report = make_report(approval_evidence)

    assert (
        report.index("Safe remediation suggestions:")
        < report.index("existing human approval workflow")
        < report.index("Evidence gaps:")
    )


def test_evidence_gaps_remain_final(
    approval_evidence
):
    report = make_report(approval_evidence)

    headings = [
        line
        for line in report.splitlines()
        if line.endswith(":")
    ]

    assert headings[-1] == "Evidence gaps:"
    assert len(headings) == 5


def test_unrelated_report_unaffected():
    report = make_report(
        make_evidence(
            "Database connection timed out."
        )
    )

    assert "existing human approval workflow" not in report


def test_mixed_evidence_report():
    report = make_report(
        make_evidence(
            "Database connection timed out.",
            "Human approval is required.",
        )
    )

    assert "Database connection timed out." in report
    assert "existing human approval workflow" in report

    validate_investigation_output(report)


def test_multiple_requirements_no_duplicate_guidance():
    report = make_report(
        make_evidence(
            "Human approval is required.",
            "Reviewer approval is required.",
        )
    )

    assert report.count(
        "A human approval requirement is reported"
    ) == 1


def test_report_deterministic(approval_evidence):
    assert (
        make_report(approval_evidence)
        == make_report(approval_evidence)
    )


def test_report_preserves_original_evidence(
    approval_evidence
):
    original = approval_evidence.model_dump()

    make_report(approval_evidence)

    assert approval_evidence.model_dump() == original
