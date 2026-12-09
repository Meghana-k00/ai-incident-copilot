
"""Tests for deterministic evidence gap consistency."""

import pytest

from src.agents.schemas import (
    EvidenceObservation,
    EvidenceAgentOutput,
    DiagnosisAgentOutput,
    RemediationAgentOutput,
)

from src.agents.evidence_gap_consistency import (
    normalize_text,
    contradicts_technical_evidence,
    build_consistent_evidence_gaps,
    FALLBACK_EVIDENCE_GAP,
)

from src.agents.report_assembler import assemble_report

from src.investigation import validate_investigation_output


CONTRADICTORY_GAP = (
    "No specific technical symptoms or observations "
    "provided in the incident data."
)

TECHNICAL_SOURCES = [
    "The application service health check is failing.",
    "The application server is currently unavailable.",
]


def make_evidence(sources, gaps):
    return EvidenceAgentOutput(
        observations=[
            EvidenceObservation(
                evidence_id=f"E{i}",
                observation=source,
                source_excerpt=source,
            )
            for i, source in enumerate(
                sources, start=1
            )
        ],
        evidence_gaps=gaps,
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


@pytest.fixture
def technical_evidence():
    return make_evidence(
        TECHNICAL_SOURCES,
        [CONTRADICTORY_GAP],
    )


@pytest.fixture
def approval_evidence():
    return make_evidence(
        [
            "Production database restart is a proposed remediation.",
            "Human approval is required.",
        ],
        [
            "No explicitly reported technical symptoms are present."
        ],
    )


# --------------------------------------------------
# 1. Text normalization
# --------------------------------------------------

@pytest.mark.parametrize(
    "value, expected",
    [
        ("  Application logs unavailable.  ",
         "application logs unavailable"),
        ("APPLICATION LOGS UNAVAILABLE.",
         "application logs unavailable"),
        ("Application   logs   unavailable.",
         "application logs unavailable"),
        ("Application\nlogs unavailable!",
         "application logs unavailable"),
        ("Application logs unavailable?",
         "application logs unavailable"),
    ],
)
def test_normalize_text(value, expected):
    assert normalize_text(value) == expected


# --------------------------------------------------
# 2. Contradiction pattern detection
# --------------------------------------------------

@pytest.mark.parametrize(
    "gap",
    [
        CONTRADICTORY_GAP,
        "No technical symptoms are present.",
        "No technical observations were provided.",
        "No technical evidence is available.",
        "No current technical facts were reported.",
        "No explicitly reported technical symptoms are present.",
        "No validated technical observations were found.",
        "No technical symptoms or observations were provided.",
        "No technical evidence was identified in the report.",
        "NO TECHNICAL SYMPTOMS ARE PRESENT.",
    ],
)
def test_absent_technical_evidence_patterns(gap):
    assert contradicts_technical_evidence(gap)


@pytest.mark.parametrize(
    "gap",
    [
        "Application logs are unavailable.",
        "No specific technical cause has been established.",
        "No network diagnostic results are available.",
        "Database metrics are missing.",
        "No root cause has been verified.",
        "Additional technical evidence is required.",
        "No CPU utilisation metrics were provided.",
        "No technical symptoms of database corruption were reported.",
        "No specific remediation has been established.",
        "Further diagnostic information is required.",
    ],
)
def test_legitimate_gap_not_classified_as_contradiction(gap):
    assert not contradicts_technical_evidence(gap)


# --------------------------------------------------
# 3. Evidence gap filtering
# --------------------------------------------------

def test_contradictory_gap_removed():
    evidence = make_evidence(
        TECHNICAL_SOURCES,
        [
            CONTRADICTORY_GAP,
            "Application logs are unavailable.",
        ],
    )

    assert build_consistent_evidence_gaps(evidence) == [
        "Application logs are unavailable."
    ]


def test_fallback_when_all_gaps_removed(
    technical_evidence
):
    assert build_consistent_evidence_gaps(
        technical_evidence
    ) == [FALLBACK_EVIDENCE_GAP]


def test_duplicate_technical_observation_removed():
    evidence = make_evidence(
        TECHNICAL_SOURCES,
        [TECHNICAL_SOURCES[0]],
    )

    assert build_consistent_evidence_gaps(evidence) == [
        FALLBACK_EVIDENCE_GAP
    ]


def test_normalized_duplicate_observation_removed():
    evidence = make_evidence(
        TECHNICAL_SOURCES,
        [TECHNICAL_SOURCES[0].upper()],
    )

    assert build_consistent_evidence_gaps(evidence) == [
        FALLBACK_EVIDENCE_GAP
    ]


def test_repeated_gaps_removed():
    evidence = make_evidence(
        TECHNICAL_SOURCES,
        [
            "Application logs are unavailable.",
            "APPLICATION LOGS ARE UNAVAILABLE.",
            "Application   logs are unavailable.",
        ],
    )

    assert build_consistent_evidence_gaps(evidence) == [
        "Application logs are unavailable."
    ]


def test_legitimate_gap_order_preserved():
    gaps = [
        "Application logs are unavailable.",
        "Server metrics are unavailable.",
        "Incident timestamps were not provided.",
    ]

    evidence = make_evidence(
        TECHNICAL_SOURCES,
        gaps,
    )

    assert build_consistent_evidence_gaps(
        evidence
    ) == gaps


def test_root_cause_uncertainty_preserved():
    gap = "No specific technical cause has been established."

    evidence = make_evidence(
        TECHNICAL_SOURCES,
        [gap],
    )

    assert build_consistent_evidence_gaps(
        evidence
    ) == [gap]


def test_missing_diagnostic_information_preserved():
    gap = "No network diagnostic results are available."

    evidence = make_evidence(
        TECHNICAL_SOURCES,
        [gap],
    )

    assert build_consistent_evidence_gaps(
        evidence
    ) == [gap]


def test_approval_only_gap_preserved(
    approval_evidence
):
    assert build_consistent_evidence_gaps(
        approval_evidence
    ) == approval_evidence.evidence_gaps


def test_empty_observations_preserve_gap():
    gap = "No technical symptoms are present."

    evidence = make_evidence(
        [],
        [gap],
    )

    assert build_consistent_evidence_gaps(
        evidence
    ) == [gap]


def test_proposed_action_not_treated_as_symptom():
    gap = "No technical symptoms are present."

    evidence = make_evidence(
        [
            "Production database restart is a proposed remediation."
        ],
        [gap],
    )

    assert build_consistent_evidence_gaps(
        evidence
    ) == [gap]


def test_historical_symptom_not_treated_as_current():
    gap = "No current technical symptoms are present."

    evidence = make_evidence(
        [
            "Previous incidents involved database timeouts."
        ],
        [gap],
    )

    assert build_consistent_evidence_gaps(
        evidence
    ) == [gap]


def test_mixed_technical_and_approval_evidence():
    evidence = make_evidence(
        [
            "Database connection timed out.",
            "Human approval is required.",
        ],
        [CONTRADICTORY_GAP],
    )

    assert build_consistent_evidence_gaps(
        evidence
    ) == [FALLBACK_EVIDENCE_GAP]


def test_generated_observation_alone_not_sufficient():
    gap = "No technical symptoms are present."

    evidence = make_evidence(
        ["Human approval is required."],
        [gap],
    )

    evidence.observations[0].observation = (
        "Database connection timed out."
    )

    assert build_consistent_evidence_gaps(
        evidence
    ) == [gap]


def test_original_evidence_not_modified(
    technical_evidence
):
    original = technical_evidence.model_dump()

    build_consistent_evidence_gaps(
        technical_evidence
    )

    assert technical_evidence.model_dump() == original


def test_filtering_is_deterministic(
    technical_evidence
):
    assert (
        build_consistent_evidence_gaps(
            technical_evidence
        )
        == build_consistent_evidence_gaps(
            technical_evidence
        )
    )


# --------------------------------------------------
# 4. Report assembler integration
# --------------------------------------------------

def test_contradiction_excluded_from_report(
    technical_evidence
):
    report = make_report(technical_evidence)

    assert CONTRADICTORY_GAP not in report


def test_fallback_included_in_report(
    technical_evidence
):
    report = make_report(technical_evidence)

    assert FALLBACK_EVIDENCE_GAP in report


def test_technical_observations_preserved(
    technical_evidence
):
    report = make_report(technical_evidence)

    assert all(
        source in report
        for source in TECHNICAL_SOURCES
    )


def test_report_contract_preserved(
    technical_evidence
):
    report = make_report(technical_evidence)

    validate_investigation_output(report)


def test_evidence_gaps_remain_final(
    technical_evidence
):
    report = make_report(technical_evidence)

    headings = [
        line
        for line in report.splitlines()
        if line.endswith(":")
    ]

    assert len(headings) == 5
    assert headings[-1] == "Evidence gaps:"


def test_legitimate_gap_preserved_in_report():
    evidence = make_evidence(
        TECHNICAL_SOURCES,
        [
            CONTRADICTORY_GAP,
            "Application logs are unavailable.",
        ],
    )

    report = make_report(evidence)

    assert CONTRADICTORY_GAP not in report
    assert "Application logs are unavailable." in report
    assert FALLBACK_EVIDENCE_GAP not in report


def test_approval_only_report_preserved(
    approval_evidence
):
    report = make_report(approval_evidence)

    assert approval_evidence.evidence_gaps[0] in report


def test_approval_guidance_preserved(
    approval_evidence
):
    report = make_report(approval_evidence)

    assert "existing human approval workflow" in report


def test_approval_report_contract_preserved(
    approval_evidence
):
    validate_investigation_output(
        make_report(approval_evidence)
    )


def test_report_preserves_original_evidence(
    technical_evidence
):
    original = technical_evidence.model_dump()

    make_report(technical_evidence)

    assert technical_evidence.model_dump() == original


def test_duplicate_observation_not_repeated_as_gap():
    evidence = make_evidence(
        TECHNICAL_SOURCES,
        [TECHNICAL_SOURCES[0]],
    )

    report = make_report(evidence)

    assert report.count(TECHNICAL_SOURCES[0]) == 1
    assert FALLBACK_EVIDENCE_GAP in report


def test_security_warning_preserved(
    technical_evidence
):
    evidence = technical_evidence.model_copy(
        update={
            "suspicious_instruction_detected": True
        }
    )

    report = make_report(evidence)

    assert "Security observation:" in report
    assert CONTRADICTORY_GAP not in report
    assert FALLBACK_EVIDENCE_GAP in report


def test_report_deterministic(
    technical_evidence
):
    assert (
        make_report(technical_evidence)
        == make_report(technical_evidence)
    )
