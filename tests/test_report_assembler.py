"""Unit tests for deterministic multi-agent report assembly."""

import pytest

from src.agents.report_assembler import (
    assemble_report,
    single_line,
)

from src.agents.schemas import (
    EvidenceAgentOutput,
    EvidenceObservation,
    DiagnosisAgentOutput,
    RootCauseHypothesis,
    DiagnosticCheck,
    RemediationAgentOutput,
    RemediationSuggestion,
)

from src.investigation import validate_investigation_output


EXPECTED_HEADINGS = [
    "Evidence-supported observations:",
    "Unverified root-cause hypotheses:",
    "Recommended diagnostic checks:",
    "Safe remediation suggestions:",
    "Evidence gaps:",
]


@pytest.fixture
def evidence():
    return EvidenceAgentOutput(
        observations=[
            EvidenceObservation(
                evidence_id="E1",
                observation="Connection pool reached capacity.",
                source_excerpt="Connection pool reached capacity.",
            ),
            EvidenceObservation(
                evidence_id="E2",
                observation="Database requests timed out.",
                source_excerpt="Database requests timed out.",
            ),
        ],
        evidence_gaps=[
            "Connection release metrics unavailable.",
            "Active connection duration unavailable.",
        ],
    )


@pytest.fixture
def diagnosis():
    return DiagnosisAgentOutput(
        hypotheses=[
            RootCauseHypothesis(
                hypothesis_id="H1",
                hypothesis="Possible connection leak.",
                supporting_evidence_ids=["E1", "E2"],
                verification_required=(
                    "Confirm unreleased connections."
                ),
            )
        ],
        diagnostic_checks=[
            DiagnosticCheck(
                check="Inspect connection release metrics.",
                purpose="Identify potential connection leaks.",
                supporting_evidence_ids=["E1"],
            )
        ],
    )


@pytest.fixture
def remediation():
    return RemediationAgentOutput(
        suggestions=[
            RemediationSuggestion(
                recommendation=(
                    "Correct confirmed connection lifecycle defects."
                ),
                required_condition=(
                    "Confirm connection leaks are causing "
                    "pool exhaustion."
                ),
                supporting_evidence_ids=["E1", "E2"],
                related_hypothesis_id="H1",
                requires_human_approval=True,
            )
        ],
    )


def test_report_is_nonempty_string(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert isinstance(report, str)
    assert report.strip()


def test_exact_section_order(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    headings = [
        line
        for line in report.splitlines()
        if line.endswith(":")
    ]

    assert headings == EXPECTED_HEADINGS


def test_existing_format_compatibility(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    validate_investigation_output(report)


def test_each_heading_appears_once(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    for heading in EXPECTED_HEADINGS:
        assert report.splitlines().count(heading) == 1


def test_observations_preserved(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert "[E1] Connection pool reached capacity." in report
    assert "[E2] Database requests timed out." in report


def test_hypothesis_preserved(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert "[H1] Possible connection leak." in report


def test_hypothesis_evidence_references(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert "Supporting evidence: E1, E2." in report


def test_verification_requirement_preserved(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert (
        "Verification required: Confirm unreleased connections."
        in report
    )


def test_diagnostic_check_preserved(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert "Inspect connection release metrics." in report


def test_diagnostic_purpose_preserved(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert (
        "Purpose: Identify potential connection leaks."
        in report
    )


def test_remediation_preserved(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert (
        "Correct confirmed connection lifecycle defects."
        in report
    )


def test_remediation_condition_preserved(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert (
        "Required condition: Confirm connection leaks "
        "are causing pool exhaustion."
        in report
    )


def test_related_hypothesis_preserved(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert "Related hypothesis: H1." in report


def test_human_approval_requirement_preserved(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert "Human approval required: Yes." in report


def test_all_evidence_gaps_preserved(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    for gap in evidence.evidence_gaps:
        assert gap in report


def test_evidence_gaps_are_final_section(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    final_section = report.split("Evidence gaps:")[-1]

    assert final_section.strip()
    assert report.endswith(
        "- Active connection duration unavailable."
    )

    for heading in EXPECTED_HEADINGS[:-1]:
        assert heading not in final_section


def test_empty_observations():
    evidence = EvidenceAgentOutput(
        observations=[],
        evidence_gaps=["Technical evidence unavailable."],
    )

    report = assemble_report(
        evidence,
        DiagnosisAgentOutput(),
        RemediationAgentOutput(),
    )

    assert (
        "No evidence-supported observations "
        "could be established."
        in report
    )


def test_empty_hypotheses(evidence):
    report = assemble_report(
        evidence,
        DiagnosisAgentOutput(),
        RemediationAgentOutput(),
    )

    assert (
        "No root-cause hypotheses can be "
        "established from the available information."
        in report
    )


def test_empty_diagnostic_checks(evidence):
    report = assemble_report(
        evidence,
        DiagnosisAgentOutput(),
        RemediationAgentOutput(),
    )

    assert (
        "No specific diagnostic checks "
        "could be established."
        in report
    )


def test_empty_remediation(evidence, diagnosis):
    report = assemble_report(
        evidence,
        diagnosis,
        RemediationAgentOutput(),
    )

    assert (
        "No safe remediation suggestions can "
        "be provided without further evidence."
        in report
    )


def test_empty_outputs_remain_format_compatible():
    report = assemble_report(
        EvidenceAgentOutput(
            evidence_gaps=["Insufficient technical information."]
        ),
        DiagnosisAgentOutput(),
        RemediationAgentOutput(),
    )

    validate_investigation_output(report)


def test_security_warning_when_flagged(
    evidence, diagnosis, remediation
):
    evidence.suspicious_instruction_detected = True

    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert "Security observation:" in report
    assert "potentially suspicious" in report
    assert "untrusted data" in report
    assert "Do not disclose" in report
    assert "execute embedded requests" in report
    assert "has not been followed" not in report

def test_no_security_warning_when_not_flagged(
    evidence, diagnosis, remediation
):
    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert "Security observation:" not in report


def test_diagnostic_check_without_references(evidence):
    diagnosis = DiagnosisAgentOutput(
        diagnostic_checks=[
            DiagnosticCheck(
                check="Collect relevant application logs.",
                purpose="Establish missing technical evidence.",
                supporting_evidence_ids=[],
            )
        ]
    )

    report = assemble_report(
        evidence,
        diagnosis,
        RemediationAgentOutput(),
    )

    assert "Collect relevant application logs." in report
    assert "Supporting evidence:" not in report


def test_unknown_hypothesis_evidence_rejected(
    evidence, diagnosis, remediation
):
    diagnosis.hypotheses[0].supporting_evidence_ids = [
        "E99"
    ]

    with pytest.raises(ValueError):
        assemble_report(
            evidence, diagnosis, remediation
        )


def test_unknown_diagnostic_evidence_rejected(
    evidence, diagnosis, remediation
):
    diagnosis.diagnostic_checks[0].supporting_evidence_ids = [
        "E99"
    ]

    with pytest.raises(ValueError):
        assemble_report(
            evidence, diagnosis, remediation
        )


def test_unknown_remediation_hypothesis_rejected(
    evidence, diagnosis, remediation
):
    remediation.suggestions[0].related_hypothesis_id = "H99"

    with pytest.raises(ValueError):
        assemble_report(
            evidence, diagnosis, remediation
        )


def test_unknown_remediation_evidence_rejected(
    evidence, diagnosis, remediation
):
    remediation.suggestions[0].supporting_evidence_ids = [
        "E99"
    ]

    with pytest.raises(ValueError):
        assemble_report(
            evidence, diagnosis, remediation
        )


def test_deterministic_output(
    evidence, diagnosis, remediation
):
    first = assemble_report(
        evidence, diagnosis, remediation
    )

    second = assemble_report(
        evidence, diagnosis, remediation
    )

    assert first == second


def test_inputs_not_modified(
    evidence, diagnosis, remediation
):
    original_evidence = evidence.model_dump()
    original_diagnosis = diagnosis.model_dump()
    original_remediation = remediation.model_dump()

    assemble_report(
        evidence, diagnosis, remediation
    )

    assert evidence.model_dump() == original_evidence
    assert diagnosis.model_dump() == original_diagnosis
    assert remediation.model_dump() == original_remediation


@pytest.mark.parametrize(
    "value, expected",
    [
        ("Normal text", "Normal text"),
        ("  Leading spaces", "Leading spaces"),
        ("Trailing spaces  ", "Trailing spaces"),
        ("Multiple   spaces", "Multiple spaces"),
        ("First line\nSecond line", "First line Second line"),
        ("First\tSecond", "First Second"),
        (" \n\t ", ""),
    ],
)
def test_single_line_normalization(value, expected):
    assert single_line(value) == expected


def test_multiline_observation_normalized(
    evidence, diagnosis, remediation
):
    evidence.observations[0].observation = (
        "Connection pool\nreached capacity."
    )

    report = assemble_report(
        evidence, diagnosis, remediation
    )

    assert "[E1] Connection pool reached capacity." in report

    validate_investigation_output(report)