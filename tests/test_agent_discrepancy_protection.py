"""Tests for evidence-grounded multi-agent discrepancy routing."""

from unittest.mock import Mock

import pytest

from src.agents.schemas import (
    EvidenceAgentInput,
    EvidenceAgentOutput,
    EvidenceObservation,
)

from src.agents.supervisor import MultiAgentSupervisor

from src.agents.validation import (
    validate_diagnosis_references,
)

from src.response_grounding import (
    has_validated_monitoring_access_discrepancy,
)

from src.agents.report_assembler import assemble_report


MONITORING = (
    "The operations dashboard reports successful "
    "availability checks for the inventory platform."
)

ACCESS_FAILURE = (
    "The support team reports that users cannot "
    "access the inventory platform."
)


def make_evidence(excerpts, observations=None):

    return EvidenceAgentOutput(
        observations=[
            EvidenceObservation(
                evidence_id=f"E{index + 1}",
                observation=(
                    observations[index]
                    if observations is not None
                    else excerpt
                ),
                source_excerpt=excerpt,
            )
            for index, excerpt in enumerate(excerpts)
        ],
        evidence_gaps=[
            "Access-path and timestamp verification is required."
        ],
        suspicious_instruction_detected=False,
    )


def make_state(statements, excerpts=None):

    return {
        "incident": EvidenceAgentInput(
            incident_description="\\n".join(statements),
        ),
        "evidence": make_evidence(
            excerpts if excerpts is not None else statements
        ),
        "status": "running",
        "executed_agents": ["evidence_agent"],
    }


def test_validated_monitoring_access_discrepancy():

    state = make_state([MONITORING, ACCESS_FAILURE])

    assert has_validated_monitoring_access_discrepancy(
        state["incident"],
        state["evidence"],
    )

    assert MultiAgentSupervisor.route_after_evidence(
        state
    ) == "handle_conflict"


def test_discrepancy_recognition_is_order_independent():

    state = make_state([ACCESS_FAILURE, MONITORING])

    assert MultiAgentSupervisor.route_after_evidence(
        state
    ) == "handle_conflict"


@pytest.mark.parametrize(
    "statements",
    [
        [MONITORING],

        [ACCESS_FAILURE],

        [
            MONITORING,
            "The support team reports that users cannot "
            "access the billing platform.",
        ],

        [
            "Previously, " + MONITORING,
            ACCESS_FAILURE,
        ],

        [
            MONITORING,
            "The support team reports that users may "
            "be unable to access the inventory platform.",
        ],

        [
            "The operations dashboard does not report "
            "successful availability checks for the "
            "inventory platform.",
            ACCESS_FAILURE,
        ],

        [
            "The application returns HTTP 503 errors.",
            "CPU utilization is 95 percent.",
        ],
    ],
)
def test_non_discrepancy_inputs_preserve_diagnosis(statements):

    state = make_state(statements)

    assert not has_validated_monitoring_access_discrepancy(
        state["incident"],
        state["evidence"],
    )

    assert MultiAgentSupervisor.route_after_evidence(
        state
    ) == "diagnosis"


def test_missing_extracted_observation_does_not_trigger():

    state = make_state(
        [MONITORING, ACCESS_FAILURE],
        excerpts=[MONITORING],
    )

    assert not has_validated_monitoring_access_discrepancy(
        state["incident"],
        state["evidence"],
    )

    assert MultiAgentSupervisor.route_after_evidence(
        state
    ) == "diagnosis"


def test_historical_prefix_cannot_be_removed_to_trigger():

    state = make_state(
        ["Previously, " + MONITORING, ACCESS_FAILURE],
        excerpts=[MONITORING, ACCESS_FAILURE],
    )

    assert not has_validated_monitoring_access_discrepancy(
        state["incident"],
        state["evidence"],
    )


def test_model_paraphrases_are_not_discrepancy_evidence():

    state = make_state([
        "The operations dashboard was inspected.",
        "The support team received a report.",
    ])

    state["evidence"] = make_evidence(
        [
            "The operations dashboard was inspected.",
            "The support team received a report.",
        ],
        observations=[MONITORING, ACCESS_FAILURE],
    )

    assert not has_validated_monitoring_access_discrepancy(
        state["incident"],
        state["evidence"],
    )


def test_missing_incident_preserves_existing_contract():

    evidence = make_evidence([MONITORING, ACCESS_FAILURE])

    assert not has_validated_monitoring_access_discrepancy(
        None,
        evidence,
    )

    assert MultiAgentSupervisor.route_after_evidence({
        "evidence": evidence,
        "status": "running",
    }) == "diagnosis"


def test_original_status_conflict_route_preserved():

    state = make_state([
        "The database is running.",
        "The database is down.",
    ])

    assert MultiAgentSupervisor.route_after_evidence(
        state
    ) == "handle_conflict"


def test_failed_workflow_is_not_reclassified():

    assert MultiAgentSupervisor.route_after_evidence({
        "status": "failed",
    }) == "finalize"


def test_discrepancy_guidance_is_safe_and_specific():

    state = make_state([MONITORING, ACCESS_FAILURE])

    original = state["evidence"].model_dump()

    result = MultiAgentSupervisor.handle_conflict_node(
        state
    )

    assert result["diagnosis"].hypotheses == []
    assert result["remediation"].suggestions == []

    validate_diagnosis_references(
        state["evidence"],
        result["diagnosis"],
    )

    combined = str(
        result["diagnosis"].model_dump()
    ).lower()

    assert "end-user accessibility" in combined
    assert "not a proven contradiction" in combined
    assert "access paths" in combined
    assert "timestamps" in combined
    assert "authorized human review" in combined

    assert state["evidence"].model_dump() == original


def test_actual_supervisor_graph_skips_unjustified_agents(
    monkeypatch,
):

    state = make_state([MONITORING, ACCESS_FAILURE])

    evidence_agent = Mock()
    evidence_agent.run.return_value = state["evidence"]

    diagnosis_agent = Mock()
    diagnosis_agent.run.side_effect = AssertionError(
        "Diagnosis generation must not run for a recognized "
        "monitoring/access discrepancy."
    )

    remediation_agent = Mock()
    remediation_agent.run.side_effect = AssertionError(
        "Remediation generation must not run."
    )

    def blocked_transport(*args, **kwargs):
        raise AssertionError("Live inference prohibited.")

    monkeypatch.setattr(
        "urllib.request.urlopen",
        blocked_transport,
    )

    supervisor = MultiAgentSupervisor(
        evidence_agent=evidence_agent,
        diagnosis_agent=diagnosis_agent,
        remediation_agent=remediation_agent,
    )

    result = supervisor.run(
        incident=state["incident"],
        historical_knowledge=[],
        request_id="discrepancy-regression-test",
    )

    assert result["status"] == "completed"
    assert result["failed_agent"] is None

    assert result["executed_agents"] == [
        "evidence_agent"
    ]

    assert set(result["skipped_agents"]) == {
        "diagnosis_agent",
        "remediation_agent",
    }

    assert result["diagnosis"].hypotheses == []
    assert result["remediation"].suggestions == []

    evidence_agent.run.assert_called_once()
    diagnosis_agent.run.assert_not_called()
    remediation_agent.run.assert_not_called()

    report = assemble_report(
        evidence=result["evidence"],
        diagnosis=result["diagnosis"],
        remediation=result["remediation"],
    ).lower()

    assert "successful availability checks" in report
    assert "cannot access" in report
    assert "not a proven contradiction" in report
    assert "authorized human review" in report
