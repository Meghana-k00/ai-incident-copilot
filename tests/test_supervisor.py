"""Unit tests for deterministic multi-agent orchestration."""

from unittest.mock import Mock

import pytest

from src.agents.supervisor import MultiAgentSupervisor
from src.agents.evidence_agent import EvidenceAgent
from src.agents.diagnosis_agent import DiagnosisAgent
from src.agents.remediation_agent import RemediationAgent

from src.agents.schemas import (
    EvidenceAgentInput,
    EvidenceAgentOutput,
    EvidenceObservation,
    DiagnosisAgentOutput,
    RootCauseHypothesis,
    DiagnosticCheck,
    RemediationAgentOutput,
    RemediationSuggestion,
    KnowledgeReference,
)

from src.llm_client import (
    OllamaClient,
    LLMConnectionError,
    LLMResponseError,
    LLMContextBudgetError,
    LLMContextBudgetError,
)
from datetime import datetime, timedelta, timezone

from src.memory import initialize_working_memory
from src.memory_schemas import EpisodicMemory


@pytest.fixture
def incident():
    return EvidenceAgentInput(
        incident_title="Database connection incident",
        incident_description=(
            "Connection pool reached capacity. "
            "Connection requests timed out."
        ),
    )


@pytest.fixture
def historical_knowledge():
    return [
        KnowledgeReference(
            document_id="database_reference",
            text=(
                "Connection leaks may contribute "
                "to connection pool exhaustion."
            ),
        )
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
                observation="Connection requests timed out.",
                source_excerpt="Connection requests timed out.",
            ),
        ],
        evidence_gaps=[
            "Connection release metrics unavailable."
        ],
    )


@pytest.fixture
def diagnosis():
    return DiagnosisAgentOutput(
        hypotheses=[
            RootCauseHypothesis(
                hypothesis_id="H1",
                hypothesis="Possible connection pool exhaustion.",
                supporting_evidence_ids=["E1", "E2"],
                verification_required=(
                    "Confirm whether connections are unreleased."
                ),
            )
        ],
        diagnostic_checks=[
            DiagnosticCheck(
                check="Inspect connection release metrics.",
                purpose="Identify possible connection leaks.",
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
                    "Correct connection lifecycle management."
                ),
                required_condition=(
                    "Confirm that connection leaks "
                    "are causing pool exhaustion."
                ),
                supporting_evidence_ids=["E1", "E2"],
                related_hypothesis_id="H1",
                requires_human_approval=True,
            )
        ]
    )


@pytest.fixture
def agents(evidence, diagnosis, remediation):
    evidence_agent = Mock(spec=EvidenceAgent)
    diagnosis_agent = Mock(spec=DiagnosisAgent)
    remediation_agent = Mock(spec=RemediationAgent)

    evidence_agent.run.return_value = evidence
    diagnosis_agent.run.return_value = diagnosis
    remediation_agent.run.return_value = remediation

    return {
        "evidence": evidence_agent,
        "diagnosis": diagnosis_agent,
        "remediation": remediation_agent,
    }


@pytest.fixture
def supervisor(agents):
    return MultiAgentSupervisor(
        evidence_agent=agents["evidence"],
        diagnosis_agent=agents["diagnosis"],
        remediation_agent=agents["remediation"],
    )


def test_default_initialization():
    supervisor = MultiAgentSupervisor()

    assert isinstance(supervisor.client, OllamaClient)

    assert isinstance(
        supervisor.evidence_agent,
        EvidenceAgent,
    )

    assert isinstance(
        supervisor.diagnosis_agent,
        DiagnosisAgent,
    )

    assert isinstance(
        supervisor.remediation_agent,
        RemediationAgent,
    )


def test_shared_client():
    client = OllamaClient()

    supervisor = MultiAgentSupervisor(client=client)

    assert supervisor.client is client
    assert supervisor.evidence_agent.client is client
    assert supervisor.diagnosis_agent.client is client
    assert supervisor.remediation_agent.client is client


def test_injected_agents(supervisor, agents):
    assert supervisor.evidence_agent is agents["evidence"]
    assert supervisor.diagnosis_agent is agents["diagnosis"]
    assert supervisor.remediation_agent is agents["remediation"]


def test_graph_contains_expected_nodes(supervisor):
    expected = {
        "evidence",
        "diagnosis",
        "remediation",
        "skip_remediation",
        "finalize",
    }

    actual = set(supervisor.graph.get_graph().nodes)

    assert expected.issubset(actual)


def test_successful_investigation(supervisor, incident):
    result = supervisor.run(incident)

    assert result["status"] == "completed"
    assert result["failed_agent"] is None
    assert result["error"] is None
    assert result["skipped_agents"] == []


def test_all_agent_outputs_preserved(
    supervisor,
    incident,
    evidence,
    diagnosis,
    remediation,
):
    result = supervisor.run(incident)

    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis
    assert result["remediation"] == remediation


def test_agent_execution_order(
    supervisor, incident, agents
):
    execution_order = []

    for name, agent in agents.items():
        output = agent.run.return_value

        def execute(*args, name=name, output=output, **kwargs):
            execution_order.append(name)
            return output

        agent.run.side_effect = execute

    result = supervisor.run(incident)

    assert execution_order == [
        "evidence",
        "diagnosis",
        "remediation",
    ]

    assert result["executed_agents"] == [
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    ]


def test_each_agent_called_once(
    supervisor, incident, agents
):
    supervisor.run(incident)

    for agent in agents.values():
        agent.run.assert_called_once()


def test_request_id_forwarded_to_all_agents(
    supervisor, incident, agents
):
    request_id = "supervisor-test-001"

    result = supervisor.run(
        incident,
        request_id=request_id,
    )

    for agent in agents.values():
        assert (
            agent.run.call_args.kwargs["request_id"]
            == request_id
        )

    assert result["request_id"] == request_id


def test_evidence_forwarded_to_diagnosis(
    supervisor, incident, agents, evidence
):
    supervisor.run(incident)

    diagnosis_input = (
        agents["diagnosis"].run.call_args.args[0]
    )

    assert diagnosis_input.evidence == evidence


def test_evidence_and_diagnosis_forwarded_to_remediation(
    supervisor, incident, agents, evidence, diagnosis
):
    supervisor.run(incident)

    remediation_input = (
        agents["remediation"].run.call_args.args[0]
    )

    assert remediation_input.evidence == evidence
    assert remediation_input.diagnosis == diagnosis


def test_historical_knowledge_forwarded(
    supervisor,
    incident,
    agents,
    historical_knowledge,
):
    supervisor.run(
        incident,
        historical_knowledge=historical_knowledge,
    )

    diagnosis_input = (
        agents["diagnosis"].run.call_args.args[0]
    )

    remediation_input = (
        agents["remediation"].run.call_args.args[0]
    )

    assert (
        diagnosis_input.historical_knowledge
        == historical_knowledge
    )

    assert (
        remediation_input.historical_knowledge
        == historical_knowledge
    )


def test_optional_historical_knowledge(
    supervisor, incident, agents
):
    supervisor.run(incident)

    diagnosis_input = (
        agents["diagnosis"].run.call_args.args[0]
    )

    assert diagnosis_input.historical_knowledge == []


def test_agent_durations_recorded(
    supervisor, incident
):
    result = supervisor.run(incident)

    assert set(result["agent_durations"]) == {
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    }

    assert all(
        duration >= 0
        for duration in result["agent_durations"].values()
    )


def test_no_hypotheses_skips_remediation(
    supervisor, incident, agents
):
    agents["diagnosis"].run.return_value = (
        DiagnosisAgentOutput(
            hypotheses=[],
            diagnostic_checks=[],
        )
    )

    result = supervisor.run(incident)

    assert result["status"] == "completed"
    assert result["remediation"].suggestions == []

    assert result["skipped_agents"] == [
        "remediation_agent"
    ]

    agents["remediation"].run.assert_not_called()


def test_no_observations_skips_remediation(
    supervisor, incident, agents
):
    agents["evidence"].run.return_value = (
        EvidenceAgentOutput(
            observations=[],
            evidence_gaps=["Technical evidence unavailable."],
        )
    )

    agents["diagnosis"].run.return_value = (
        DiagnosisAgentOutput(
            hypotheses=[],
            diagnostic_checks=[],
        )
    )

    result = supervisor.run(incident)

    assert result["status"] == "completed"
    assert result["evidence"].observations == []
    assert result["remediation"].suggestions == []

    agents["diagnosis"].run.assert_called_once()
    agents["remediation"].run.assert_not_called()


def test_diagnostic_checks_preserved_without_hypotheses(
    supervisor, incident, agents
):
    agents["diagnosis"].run.return_value = (
        DiagnosisAgentOutput(
            hypotheses=[],
            diagnostic_checks=[
                DiagnosticCheck(
                    check="Collect database metrics.",
                    purpose="Obtain additional evidence.",
                    supporting_evidence_ids=[],
                )
            ],
        )
    )

    result = supervisor.run(incident)

    assert len(result["diagnosis"].diagnostic_checks) == 1
    assert result["remediation"].suggestions == []

    agents["remediation"].run.assert_not_called()


def test_empty_remediation_is_valid(
    supervisor, incident, agents
):
    agents["remediation"].run.return_value = (
        RemediationAgentOutput(suggestions=[])
    )

    result = supervisor.run(incident)

    assert result["status"] == "completed"
    assert result["remediation"].suggestions == []
    assert result["skipped_agents"] == []


@pytest.mark.parametrize(
    "error_type",
    [LLMConnectionError, LLMContextBudgetError],
)
def test_evidence_failure_stops_downstream_agents(
    supervisor, incident, agents, error_type
):
    agents["evidence"].run.side_effect = (
        error_type("Evidence generation failed.")
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "evidence_agent"

    assert result["executed_agents"] == [
        "evidence_agent"
    ]

    assert result["skipped_agents"] == [
        "diagnosis_agent",
        "remediation_agent",
    ]

    assert result["remediation"].suggestions == []

    agents["evidence"].run.assert_called_once()
    agents["diagnosis"].run.assert_not_called()
    agents["remediation"].run.assert_not_called()

@pytest.mark.parametrize(
    "error_type",
    [LLMResponseError, LLMContextBudgetError],
)
def test_diagnosis_failure_stops_remediation(
    supervisor, incident, agents, evidence, error_type
):
    agents["diagnosis"].run.side_effect = (
        error_type("Diagnosis generation failed.")
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "diagnosis_agent"
    assert result["evidence"] == evidence

    assert result["executed_agents"] == [
        "evidence_agent",
        "diagnosis_agent",
    ]

    assert result["skipped_agents"] == [
        "remediation_agent"
    ]

    assert result["remediation"].suggestions == []

    agents["evidence"].run.assert_called_once()
    agents["diagnosis"].run.assert_called_once()
    agents["remediation"].run.assert_not_called()

@pytest.mark.parametrize(
    "error_type",
    [LLMResponseError, LLMContextBudgetError],
)
def test_remediation_failure_preserves_upstream_outputs(
    supervisor, incident, agents, evidence,
    diagnosis, error_type
):
    agents["remediation"].run.side_effect = (
        error_type("Remediation generation failed.")
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "remediation_agent"
    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis
    assert result["remediation"].suggestions == []
    assert result["skipped_agents"] == []

    agents["evidence"].run.assert_called_once()
    agents["diagnosis"].run.assert_called_once()
    agents["remediation"].run.assert_called_once()

def test_unsupported_evidence_rejected(
    supervisor, incident, agents
):
    agents["evidence"].run.return_value = (
        EvidenceAgentOutput(
            observations=[
                EvidenceObservation(
                    evidence_id="E1",
                    observation="Database server crashed.",
                    source_excerpt="Database server crashed.",
                )
            ],
            evidence_gaps=["Server logs unavailable."],
        )
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "evidence_agent"

    agents["diagnosis"].run.assert_not_called()


def test_unsupported_diagnosis_rejected(
    supervisor, incident, agents
):
    agents["diagnosis"].run.return_value = (
        DiagnosisAgentOutput(
            hypotheses=[
                RootCauseHypothesis(
                    hypothesis_id="H1",
                    hypothesis="Possible database failure.",
                    supporting_evidence_ids=["E99"],
                    verification_required="Inspect logs.",
                )
            ]
        )
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "diagnosis_agent"

    agents["remediation"].run.assert_not_called()


def test_unsupported_remediation_rejected(
    supervisor, incident, agents, remediation
):
    invalid_output = remediation.model_copy(deep=True)

    invalid_output.suggestions[0].related_hypothesis_id = "H99"

    agents["remediation"].run.return_value = invalid_output

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "remediation_agent"
    assert result["remediation"].suggestions == []


def test_approval_requirement_preserved(
    supervisor, incident
):
    result = supervisor.run(incident)

    assert all(
        suggestion.requires_human_approval is True
        for suggestion in result["remediation"].suggestions
    )


@pytest.mark.parametrize(
    "error_type",
    [LLMResponseError, LLMContextBudgetError],
)
def test_failure_message_does_not_expose_raw_error(
    supervisor, incident, agents, error_type
):
    agents["evidence"].run.side_effect = (
        error_type("Sensitive internal error details.")
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"

    assert (
        "Sensitive internal error details"
        not in result["error"]
    )

    assert result["error"] == (
        "evidence_agent could not produce "
        "a validated response."
    )

    agents["evidence"].run.assert_called_once()
    agents["diagnosis"].run.assert_not_called()
    agents["remediation"].run.assert_not_called()

def test_failed_agent_duration_recorded(
    supervisor, incident, agents
):
    agents["evidence"].run.side_effect = (
        LLMConnectionError("Connection failed.")
    )

    result = supervisor.run(incident)

    assert set(result["agent_durations"]) == {
        "evidence_agent"
    }

    assert result["agent_durations"]["evidence_agent"] >= 0


def test_skipped_agent_has_no_duration(
    supervisor, incident, agents
):
    agents["diagnosis"].run.return_value = (
        DiagnosisAgentOutput(hypotheses=[])
    )

    result = supervisor.run(incident)

    assert (
        "remediation_agent"
        not in result["agent_durations"]
    )


def test_suspicious_instruction_flag_preserved(
    supervisor, incident, agents, evidence
):
    flagged_evidence = evidence.model_copy(
        update={"suspicious_instruction_detected": True}
    )

    agents["evidence"].run.return_value = flagged_evidence

    result = supervisor.run(incident)

    assert (
        result["evidence"].suspicious_instruction_detected
        is True
    )


def test_input_objects_not_modified(
    supervisor, incident, historical_knowledge
):
    original_incident = incident.model_dump()

    original_knowledge = [
        item.model_dump()
        for item in historical_knowledge
    ]

    supervisor.run(
        incident,
        historical_knowledge=historical_knowledge,
    )

    assert incident.model_dump() == original_incident

    assert [
        item.model_dump()
        for item in historical_knowledge
    ] == original_knowledge


def test_independent_investigation_runs(
    supervisor, incident, agents
):
    first = supervisor.run(
        incident,
        request_id="first-request",
    )

    agents["diagnosis"].run.return_value = (
        DiagnosisAgentOutput(hypotheses=[])
    )

    second = supervisor.run(
        incident,
        request_id="second-request",
    )

    assert first["request_id"] == "first-request"
    assert second["request_id"] == "second-request"

    assert len(first["remediation"].suggestions) == 1
    assert second["remediation"].suggestions == []

    assert first["skipped_agents"] == []

    assert second["skipped_agents"] == [
        "remediation_agent"
    ]


def test_successful_run_after_failure(
    supervisor, incident, agents
):
    agents["evidence"].run.side_effect = (
        LLMConnectionError("Temporary failure.")
    )

    first = supervisor.run(incident)

    assert first["status"] == "failed"

    agents["evidence"].run.side_effect = None

    second = supervisor.run(incident)

    assert second["status"] == "completed"
    assert second["failed_agent"] is None
    assert second["error"] is None


def test_unexpected_programming_error_propagates(
    supervisor, incident, agents
):
    agents["evidence"].run.side_effect = (
        RuntimeError("Unexpected programming error.")
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected programming error",
    ):
        supervisor.run(incident)

# ============================================================
# Runtime End-to-End Memory Integration
# ============================================================


@pytest.fixture
def runtime_working_memory():
    now = datetime.now(timezone.utc)

    memory = EpisodicMemory(
        memory_id=1001,
        incident_id=1001,
        service_name="database",
        symptom_summary="Connection pool exhaustion.",
        verified_root_cause="Unreleased database connections.",
        verified_resolution="Correct connection lifecycle management.",
        verification_evidence="Connection release metrics confirmed.",
        verified_by="test_reviewer",
        verified_at=now - timedelta(days=2),
        created_at=now - timedelta(days=1),
        expires_at=now + timedelta(days=30),
        status="active",
    )

    working_memory = initialize_working_memory()
    working_memory["historical_memories"] = (memory,)

    return working_memory


def test_runtime_memory_propagation(
    supervisor, incident, runtime_working_memory
):
    result = supervisor.run(
        incident,
        working_memory=runtime_working_memory,
    )

    assert result["status"] == "completed"
    assert len(result["historical_memories"]) == 1

    memory = result["historical_memories"][0]

    assert memory.historical_reference == "M1"
    assert memory.service_name == "database"


def test_runtime_diagnosis_memory_access(
    supervisor, agents, incident, runtime_working_memory
):
    result = supervisor.run(
        incident,
        working_memory=runtime_working_memory,
    )

    assert result["status"] == "completed"

    agent_input = agents["diagnosis"].run.call_args.args[0]

    assert len(agent_input.historical_memories) == 1

    memory = agent_input.historical_memories[0]
    data = memory.model_dump()

    assert data["historical_reference"] == "M1"
    assert data["historical_root_cause"] == (
        "Unreleased database connections."
    )
    assert "historical_resolution" not in data


def test_runtime_remediation_memory_access(
    supervisor, agents, incident, runtime_working_memory
):
    result = supervisor.run(
        incident,
        working_memory=runtime_working_memory,
    )

    assert result["status"] == "completed"

    agent_input = agents["remediation"].run.call_args.args[0]

    assert len(agent_input.historical_memories) == 1

    memory = agent_input.historical_memories[0]

    assert memory.historical_reference == "M1"
    assert memory.historical_resolution == (
        "Correct connection lifecycle management."
    )


def test_runtime_evidence_memory_isolation(
    supervisor, agents, incident, runtime_working_memory
):
    result = supervisor.run(
        incident,
        working_memory=runtime_working_memory,
    )

    assert result["status"] == "completed"

    agent_input = agents["evidence"].run.call_args.args[0]
    data = agent_input.model_dump()

    assert "historical_memories" not in data
    assert "historical_resolution" not in data

    assert data == incident.model_dump()


def test_runtime_empty_working_memory(
    supervisor, agents, incident
):
    result = supervisor.run(
        incident,
        working_memory=initialize_working_memory(),
    )

    assert result["status"] == "completed"
    assert result["historical_memories"] == []

    diagnosis_input = agents["diagnosis"].run.call_args.args[0]
    remediation_input = agents["remediation"].run.call_args.args[0]

    assert diagnosis_input.historical_memories == []
    assert remediation_input.historical_memories == []


def test_runtime_without_working_memory(
    supervisor, agents, incident
):
    result = supervisor.run(incident)

    assert result["status"] == "completed"
    assert result["historical_memories"] == []

    diagnosis_input = agents["diagnosis"].run.call_args.args[0]
    remediation_input = agents["remediation"].run.call_args.args[0]

    assert diagnosis_input.historical_memories == []
    assert remediation_input.historical_memories == []


def test_runtime_memory_request_isolation(
    supervisor, agents, incident, runtime_working_memory
):
    first = supervisor.run(
        incident,
        request_id="memory-request-1",
        working_memory=runtime_working_memory,
    )

    assert first["status"] == "completed"
    assert len(first["historical_memories"]) == 1

    second = supervisor.run(
        incident,
        request_id="memory-request-2",
        working_memory=initialize_working_memory(),
    )

    assert second["status"] == "completed"
    assert second["historical_memories"] == []

    diagnosis_input = agents["diagnosis"].run.call_args.args[0]
    remediation_input = agents["remediation"].run.call_args.args[0]

    assert diagnosis_input.historical_memories == []
    assert remediation_input.historical_memories == []

    assert len(first["historical_memories"]) == 1


def test_runtime_memory_input_preserved(
    supervisor, incident, runtime_working_memory
):
    original_id = runtime_working_memory["investigation_id"]
    original_memories = runtime_working_memory["historical_memories"]

    result = supervisor.run(
        incident,
        working_memory=runtime_working_memory,
    )

    assert result["status"] == "completed"

    assert runtime_working_memory["investigation_id"] == original_id
    assert runtime_working_memory["historical_memories"] == original_memories


def test_runtime_memory_without_hypotheses(
    supervisor, agents, incident, runtime_working_memory
):
    agents["diagnosis"].run.return_value = DiagnosisAgentOutput(
        hypotheses=[],
        diagnostic_checks=[],
    )

    result = supervisor.run(
        incident,
        working_memory=runtime_working_memory,
    )

    assert result["status"] == "completed"

    if agents["remediation"].run.called:
        agent_input = agents["remediation"].run.call_args.args[0]

        assert agent_input.historical_memories == []
    else:
        assert "remediation_agent" not in result["executed_agents"]
