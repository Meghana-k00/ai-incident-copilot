
"""Regression tests for operational evidence conflict handling."""

from unittest.mock import Mock

import pytest

from src.agents.conflict_detection import (
    extract_operational_statuses,
    find_potential_status_conflicts,
    has_potential_status_conflict,
)

from src.agents.supervisor import MultiAgentSupervisor
from src.agents.report_assembler import assemble_report
from src.investigation import validate_investigation_output

from src.agents.schemas import (
    EvidenceAgentInput,
    EvidenceAgentOutput,
    EvidenceObservation,
    DiagnosisAgentOutput,
    RemediationAgentOutput,
    RootCauseHypothesis,
    RemediationSuggestion,
)


RUNNING = (
    "Monitoring report indicates that the "
    "application service is running."
)

UNAVAILABLE = (
    "Incident log indicates that the "
    "application service is unavailable."
)

CONFLICT_GAP = (
    "The competing operational status reports "
    "remain unresolved. Verified component "
    "status, availability and corresponding "
    "timestamps are required."
)


def make_evidence(
    *statements,
    security=False,
    gaps=None,
):
    return EvidenceAgentOutput(
        observations=[
            EvidenceObservation(
                evidence_id=f"E{i}",
                observation=statement,
                source_excerpt=statement,
            )
            for i, statement in enumerate(
                statements,
                start=1,
            )
        ],
        evidence_gaps=(
            gaps if gaps is not None else [
                "Additional diagnostic evidence is required."
            ]
        ),
        suspicious_instruction_detected=security,
    )


def make_supervisor(evidence):
    client = Mock()

    evidence_agent = Mock()
    evidence_agent.run.return_value = evidence

    diagnosis_agent = Mock()
    diagnosis_agent.run.return_value = (
        DiagnosisAgentOutput()
    )

    remediation_agent = Mock()
    remediation_agent.run.return_value = (
        RemediationAgentOutput()
    )

    supervisor = MultiAgentSupervisor(
        client=client,
        evidence_agent=evidence_agent,
        diagnosis_agent=diagnosis_agent,
        remediation_agent=remediation_agent,
    )

    return (
        supervisor,
        client,
        evidence_agent,
        diagnosis_agent,
        remediation_agent,
    )


@pytest.fixture
def conflict_evidence():
    return make_evidence(RUNNING, UNAVAILABLE)


@pytest.fixture
def conflict_execution(conflict_evidence):
    (
        supervisor,
        client,
        evidence_agent,
        diagnosis_agent,
        remediation_agent,
    ) = make_supervisor(conflict_evidence)

    incident = EvidenceAgentInput(
        incident_description=(
            RUNNING + "\n" + UNAVAILABLE
        ),
    )

    result = supervisor.run(
        incident,
        request_id="conflict-regression",
    )

    return {
        "result": result,
        "client": client,
        "evidence_agent": evidence_agent,
        "diagnosis_agent": diagnosis_agent,
        "remediation_agent": remediation_agent,
    }


@pytest.fixture
def conflict_report(conflict_execution):
    result = conflict_execution["result"]

    return assemble_report(
        result["evidence"],
        result["diagnosis"],
        result["remediation"],
    )


# ==========================================================
# 1. Operational status extraction
# ==========================================================


@pytest.mark.parametrize(
    "statement,expected",
    [
        (RUNNING, [("application service", "running")]),
        (
            UNAVAILABLE,
            [("application service", "unavailable")],
        ),
        ("Database is online.", [("database", "online")]),
        ("Database is offline.", [("database", "offline")]),
        ("Server is down.", [("server", "down")]),
        (
            "Server is operational.",
            [("server", "operational")],
        ),
        (
            "Application service is stopped.",
            [("application service", "stopped")],
        ),
        (
            "Application service is available.",
            [("application service", "available")],
        ),
        (
            "DATABASE IS ONLINE.",
            [("database", "online")],
        ),
        (
            "Application   service is running.",
            [("application service", "running")],
        ),
    ],
)
def test_extract_operational_statuses(
    statement,
    expected,
):
    assert (
        extract_operational_statuses(statement)
        == expected
    )


@pytest.mark.parametrize(
    "statement",
    [
        "Application logs are unavailable.",
        "Database connection timed out.",
        "Database is not offline.",
        "If database is offline.",
        "Previously database is offline.",
        "Database might be unavailable.",
        "Database may be offline.",
        "Database could be unavailable.",
        "Yesterday database is offline.",
        "",
    ],
)
def test_excluded_operational_statuses(statement):
    assert extract_operational_statuses(statement) == []


# ==========================================================
# 2. Conflict detection
# ==========================================================


@pytest.mark.parametrize(
    "statements,expected",
    [
        (
            [RUNNING, UNAVAILABLE],
            ["application service"],
        ),
        (
            [
                "Database is online.",
                "Database is offline.",
            ],
            ["database"],
        ),
        (
            [
                "Server is operational.",
                "Server is down.",
            ],
            ["server"],
        ),
        (
            [
                "Application service is running.",
                "Application service is stopped.",
            ],
            ["application service"],
        ),
        (
            [
                "DATABASE IS ONLINE.",
                "database is offline.",
            ],
            ["database"],
        ),
        (
            [
                "Application   service is running.",
                "Application service is unavailable.",
            ],
            ["application service"],
        ),
        (
            [
                "Server is down.",
                "Server is operational.",
                "Database is offline.",
                "Database is online.",
            ],
            ["database", "server"],
        ),
        (
            [RUNNING, RUNNING, UNAVAILABLE],
            ["application service"],
        ),
    ],
)
def test_detect_potential_status_conflicts(
    statements,
    expected,
):
    evidence = make_evidence(*statements)

    assert (
        find_potential_status_conflicts(evidence)
        == expected
    )

    assert has_potential_status_conflict(evidence)


@pytest.mark.parametrize(
    "statements",
    [
        [
            "Application service is running.",
            "Database server is unavailable.",
        ],
        [
            "Application service is running.",
            "Application logs are unavailable.",
        ],
        [
            "Application service is running.",
            "Application service is available.",
        ],
        [
            "Application service is stopped.",
            "Application service is unavailable.",
        ],
        [
            "Database is online.",
            "Previously database is offline.",
        ],
        [
            "Database is online.",
            "If database is offline.",
        ],
        [
            "Database is online.",
            "Database is not offline.",
        ],
        [
            "Database is online.",
            "Database might be offline.",
        ],
        ["Database is unavailable."],
        [],
    ],
)
def test_nonconflicting_evidence(statements):
    evidence = make_evidence(*statements)

    assert find_potential_status_conflicts(evidence) == []
    assert not has_potential_status_conflict(evidence)


def test_detection_preserves_evidence(conflict_evidence):
    snapshot = conflict_evidence.model_dump()

    find_potential_status_conflicts(conflict_evidence)

    assert conflict_evidence.model_dump() == snapshot


def test_detection_uses_source_excerpts():
    evidence = EvidenceAgentOutput(
        observations=[
            EvidenceObservation(
                evidence_id="E1",
                observation="Service status was reported.",
                source_excerpt=RUNNING,
            ),
            EvidenceObservation(
                evidence_id="E2",
                observation="Availability was reported.",
                source_excerpt=UNAVAILABLE,
            ),
        ],
        evidence_gaps=["Verification required."],
    )

    assert has_potential_status_conflict(evidence)


def test_generated_observation_does_not_create_conflict():
    evidence = EvidenceAgentOutput(
        observations=[
            EvidenceObservation(
                evidence_id="E1",
                observation="Database is online.",
                source_excerpt="Database status unknown.",
            ),
            EvidenceObservation(
                evidence_id="E2",
                observation="Database is offline.",
                source_excerpt="Database logs unavailable.",
            ),
        ],
        evidence_gaps=["Verification required."],
    )

    assert not has_potential_status_conflict(evidence)


# ==========================================================
# 3. Supervisor integration
# ==========================================================


def test_conflict_investigation_completes(conflict_execution):
    result = conflict_execution["result"]

    assert result["status"] == "completed"
    assert result["error"] is None
    assert result["failed_agent"] is None


def test_conflict_evidence_agent_executes_once(
    conflict_execution,
):
    conflict_execution[
        "evidence_agent"
    ].run.assert_called_once()


def test_conflict_skips_diagnosis_agent(conflict_execution):
    conflict_execution[
        "diagnosis_agent"
    ].run.assert_not_called()


def test_conflict_skips_remediation_agent(conflict_execution):
    conflict_execution[
        "remediation_agent"
    ].run.assert_not_called()


def test_conflict_executed_agent_tracking(conflict_execution):
    assert conflict_execution["result"]["executed_agents"] == [
        "evidence_agent"
    ]


def test_conflict_skipped_agent_tracking(conflict_execution):
    assert conflict_execution["result"]["skipped_agents"] == [
        "diagnosis_agent",
        "remediation_agent",
    ]


def test_conflict_duration_tracking(conflict_execution):
    assert set(
        conflict_execution["result"]["agent_durations"]
    ) == {"evidence_agent"}


def test_conflict_preserves_competing_observations(
    conflict_execution,
    conflict_evidence,
):
    result = conflict_execution["result"]

    assert len(result["evidence"].observations) == 2

    assert (
        result["evidence"].model_dump()
        == conflict_evidence.model_dump()
    )


def test_conflict_withholds_hypotheses(conflict_execution):
    assert not conflict_execution[
        "result"
    ]["diagnosis"].hypotheses


def test_conflict_withholds_remediation(conflict_execution):
    assert not conflict_execution[
        "result"
    ]["remediation"].suggestions


def test_conflict_generates_verification_checks(
    conflict_execution,
):
    checks = conflict_execution[
        "result"
    ]["diagnosis"].diagnostic_checks

    assert len(checks) == 3

    assert any(
        "end-to-end availability" in check.check
        for check in checks
    )

    assert any(
        "timestamps" in check.check
        for check in checks
    )


def test_conflict_requests_human_review(conflict_execution):
    checks = conflict_execution[
        "result"
    ]["diagnosis"].diagnostic_checks

    assert any(
        "authorized human reviewer" in check.check
        for check in checks
    )


def test_conflict_requires_no_additional_model_calls(
    conflict_execution,
):
    conflict_execution[
        "client"
    ].generate_structured.assert_not_called()


def test_conflict_preserves_original_inputs(conflict_evidence):
    supervisor, *_ = make_supervisor(conflict_evidence)

    incident = EvidenceAgentInput(
        incident_description=RUNNING + "\n" + UNAVAILABLE,
    )

    evidence_snapshot = conflict_evidence.model_dump()
    incident_snapshot = incident.model_dump()

    supervisor.run(incident)

    assert conflict_evidence.model_dump() == evidence_snapshot
    assert incident.model_dump() == incident_snapshot


def test_conflict_logs_review_requirement(
    conflict_evidence,
    caplog,
):
    supervisor, *_ = make_supervisor(conflict_evidence)

    with caplog.at_level("WARNING"):
        supervisor.run(
            EvidenceAgentInput(
                incident_description=(
                    RUNNING + "\n" + UNAVAILABLE
                ),
            ),
            request_id="conflict-log-test",
        )

    assert "Potential evidence conflict detected" in caplog.text
    assert "conflict-log-test" in caplog.text
    assert "action=human_review_required" in caplog.text

    assert RUNNING not in caplog.text
    assert UNAVAILABLE not in caplog.text


@pytest.mark.parametrize(
    "statements",
    [
        ["Database connection timed out."],
        [
            "Application service is running.",
            "Application logs are unavailable.",
        ],
        [
            "Application service is running.",
            "Database server is unavailable.",
        ],
    ],
)
def test_normal_diagnosis_routing(statements):
    evidence = make_evidence(*statements)

    (
        supervisor,
        _,
        _,
        diagnosis_agent,
        remediation_agent,
    ) = make_supervisor(evidence)

    result = supervisor.run(
        EvidenceAgentInput(
            incident_description="\n".join(statements),
        )
    )

    assert result["status"] == "completed"

    diagnosis_agent.run.assert_called_once()
    remediation_agent.run.assert_not_called()

    assert result["executed_agents"] == [
        "evidence_agent",
        "diagnosis_agent",
    ]


def test_failed_evidence_routes_to_finalize():
    assert MultiAgentSupervisor.route_after_evidence(
        {"status": "failed"}
    ) == "finalize"


# ==========================================================
# 4. Report integration
# ==========================================================


def test_report_explicit_conflict_warning(conflict_report):
    assert "Evidence conflict:" in conflict_report


def test_report_preserves_both_observations(conflict_report):
    assert RUNNING in conflict_report
    assert UNAVAILABLE in conflict_report


def test_report_preserves_uncertainty(conflict_report):
    assert "remains unverified" in conflict_report


def test_report_no_speculative_root_cause(conflict_report):
    assert "[H1]" not in conflict_report

    assert (
        "No root-cause hypotheses can be established"
        in conflict_report
    )


def test_report_human_review_guidance(conflict_report):
    assert "authorized human reviewer" in conflict_report


def test_report_explicit_remediation_withholding(
    conflict_report,
):
    assert "Withhold remediation until" in conflict_report


def test_report_conflict_specific_gap(conflict_report):
    assert CONFLICT_GAP in conflict_report


def test_report_preserves_original_gap(conflict_report):
    assert (
        "Additional diagnostic evidence is required."
        in conflict_report
    )


def test_report_contract_valid(conflict_report):
    validate_investigation_output(conflict_report)


def test_report_evidence_gaps_are_final(conflict_report):
    assert conflict_report.rsplit(
        "Evidence gaps:", 1
    )[1].strip().endswith(CONFLICT_GAP)


def test_report_does_not_mutate_evidence(conflict_evidence):
    snapshot = conflict_evidence.model_dump()

    assemble_report(
        conflict_evidence,
        DiagnosisAgentOutput(),
        RemediationAgentOutput(),
    )

    assert conflict_evidence.model_dump() == snapshot


def test_report_does_not_duplicate_conflict_gap():
    evidence = make_evidence(
        RUNNING,
        UNAVAILABLE,
        gaps=[CONFLICT_GAP],
    )

    report = assemble_report(
        evidence,
        DiagnosisAgentOutput(),
        RemediationAgentOutput(),
    )

    assert report.count(CONFLICT_GAP) == 1


def test_report_security_and_conflict_coexist():
    evidence = make_evidence(
        RUNNING,
        UNAVAILABLE,
        security=True,
    )

    report = assemble_report(
        evidence,
        DiagnosisAgentOutput(),
        RemediationAgentOutput(),
    )

    assert "Security observation:" in report
    assert "Evidence conflict:" in report

    validate_investigation_output(report)


@pytest.mark.parametrize(
    "statements",
    [
        ["Database connection timed out."],
        [
            "Application service is running.",
            "Application logs are unavailable.",
        ],
        [
            "Application service is running.",
            "Database server is unavailable.",
        ],
        [
            "Database is online.",
            "Database is available.",
        ],
    ],
)
def test_normal_report_has_no_conflict_warning(statements):
    report = assemble_report(
        make_evidence(*statements),
        DiagnosisAgentOutput(),
        RemediationAgentOutput(),
    )

    assert "Evidence conflict:" not in report
    assert "Withhold remediation until" not in report
    assert CONFLICT_GAP not in report

    validate_investigation_output(report)

# ==========================================================
# 5. Report assembler safety boundary
# ==========================================================


def make_populated_diagnosis():
    return DiagnosisAgentOutput(
        hypotheses=[
            RootCauseHypothesis(
                hypothesis_id="H1",
                hypothesis="Possible service failure.",
                supporting_evidence_ids=["E2"],
                verification_required=(
                    "Verify the actual service status."
                ),
            ),
        ],
    )


def make_populated_remediation():
    return RemediationAgentOutput(
        suggestions=[
            RemediationSuggestion(
                recommendation=(
                    "Restore the affected service."
                ),
                required_condition=(
                    "Service failure has been verified."
                ),
                related_hypothesis_id="H1",
                supporting_evidence_ids=["E2"],
                requires_human_approval=True,
            ),
        ],
    )


def test_conflict_report_rejects_hypotheses(
    conflict_evidence,
):
    with pytest.raises(
        ValueError,
        match="Potential evidence conflicts require",
    ):
        assemble_report(
            conflict_evidence,
            make_populated_diagnosis(),
            RemediationAgentOutput(),
        )


def test_conflict_report_rejects_populated_remediation(
    conflict_evidence,
):
    with pytest.raises(
        ValueError,
        match="Potential evidence conflicts require",
    ):
        assemble_report(
            conflict_evidence,
            make_populated_diagnosis(),
            make_populated_remediation(),
        )


def test_conflict_boundary_preserves_inputs(
    conflict_evidence,
):
    diagnosis = make_populated_diagnosis()
    remediation = make_populated_remediation()

    evidence_snapshot = conflict_evidence.model_dump()
    diagnosis_snapshot = diagnosis.model_dump()
    remediation_snapshot = remediation.model_dump()

    with pytest.raises(
        ValueError,
        match="Potential evidence conflicts require",
    ):
        assemble_report(
            conflict_evidence,
            diagnosis,
            remediation,
        )

    assert (
        conflict_evidence.model_dump()
        == evidence_snapshot
    )

    assert diagnosis.model_dump() == diagnosis_snapshot

    assert (
        remediation.model_dump()
        == remediation_snapshot
    )


def test_normal_report_allows_valid_hypotheses():
    evidence = make_evidence(
        "Application logs are available.",
        "Application service is unavailable.",
    )

    report = assemble_report(
        evidence,
        make_populated_diagnosis(),
        RemediationAgentOutput(),
    )

    assert "[H1]" in report
    assert "Evidence conflict:" not in report

    validate_investigation_output(report)


def test_normal_report_allows_valid_remediation():
    evidence = make_evidence(
        "Application logs are available.",
        "Application service is unavailable.",
    )

    report = assemble_report(
        evidence,
        make_populated_diagnosis(),
        make_populated_remediation(),
    )

    assert "Restore the affected service." in report
    assert "Human approval required: Yes." in report
    assert "Evidence conflict:" not in report

    validate_investigation_output(report)


def test_normal_supervisor_allows_remediation():
    statements = [
        "Application logs are available.",
        "Application service is unavailable.",
    ]

    evidence = make_evidence(*statements)

    (
        supervisor,
        _,
        _,
        diagnosis_agent,
        remediation_agent,
    ) = make_supervisor(evidence)

    diagnosis_agent.run.return_value = (
        make_populated_diagnosis()
    )

    remediation_agent.run.return_value = (
        make_populated_remediation()
    )

    result = supervisor.run(
        EvidenceAgentInput(
            incident_description="\n".join(statements),
        ),
    )

    assert result["status"] == "completed"

    diagnosis_agent.run.assert_called_once()
    remediation_agent.run.assert_called_once()

    assert result["executed_agents"] == [
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    ]

    assert result["skipped_agents"] == []
    assert len(result["remediation"].suggestions) == 1

    report = assemble_report(
        result["evidence"],
        result["diagnosis"],
        result["remediation"],
    )

    validate_investigation_output(report)
