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


from src.model_router import (
    ModelRouter,
    RoutingPolicy,
    RoutingMode,
    OllamaRuntimeDiscovery,
)


def test_supervisor_routing_disabled_by_default():
    supervisor = MultiAgentSupervisor()

    assert supervisor.routing_policy is None
    assert supervisor.model_router is None


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_supervisor_accepts_routing_policy(mode):
    policy = RoutingPolicy(mode=mode)

    supervisor = MultiAgentSupervisor(
        routing_policy=policy,
    )

    assert supervisor.routing_policy is policy
    assert isinstance(
        supervisor.model_router,
        ModelRouter,
    )
    assert supervisor.model_router.policy is policy


@pytest.mark.parametrize(
    "policy",
    [
        {},
        True,
        False,
        "experimental",
        1,
        RoutingMode.EXPERIMENTAL,
    ],
)
def test_supervisor_rejects_invalid_routing_policy(policy):
    with pytest.raises(
        TypeError,
        match="Invalid supervisor routing policy",
    ):
        MultiAgentSupervisor(
            routing_policy=policy,
        )


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_routing_configuration_preserves_injected_client(mode):
    from src.llm_client import OllamaClient

    client = OllamaClient()

    supervisor = MultiAgentSupervisor(
        client=client,
        routing_policy=RoutingPolicy(mode=mode),
    )

    assert supervisor.client is client
    assert supervisor.evidence_agent.client is client
    assert supervisor.diagnosis_agent.client is client
    assert supervisor.remediation_agent.client is client


def test_routing_configuration_preserves_injected_agents():
    from unittest.mock import Mock

    evidence = Mock()
    diagnosis = Mock()
    remediation = Mock()

    supervisor = MultiAgentSupervisor(
        evidence_agent=evidence,
        diagnosis_agent=diagnosis,
        remediation_agent=remediation,
        routing_policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        ),
    )

    assert supervisor.evidence_agent is evidence
    assert supervisor.diagnosis_agent is diagnosis
    assert supervisor.remediation_agent is remediation


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_routing_configuration_requires_no_network(
    monkeypatch,
    mode,
):
    from src.llm_client import OllamaClient

    def forbidden(*args, **kwargs):
        pytest.fail(
            "Supervisor configuration must not perform network I/O."
        )

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaRuntimeDiscovery,
        "_fetch",
        forbidden,
    )

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(mode=mode),
    )

    assert supervisor.model_router is not None


def test_supervisor_configuration_does_not_select_model(
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail(
            "Configuration must not activate model selection."
        )

    monkeypatch.setattr(
        ModelRouter,
        "select",
        forbidden,
    )

    monkeypatch.setattr(
        ModelRouter,
        "select_for_prompt",
        forbidden,
    )

    monkeypatch.setattr(
        ModelRouter,
        "select_eligible",
        forbidden,
    )

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        ),
    )

    assert supervisor.model_router is not None


def test_supervisor_routing_policy_is_keyword_only():
    import inspect

    parameter = inspect.signature(
        MultiAgentSupervisor
    ).parameters["routing_policy"]

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize(
    "model",
    ["qwen2.5:1.5b", "qwen2.5:3b"],
)
def test_build_registered_model_client(mode, model):
    from src.llm_client import OllamaClient

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(mode=mode),
    )

    client = supervisor.build_model_client(model)

    assert isinstance(client, OllamaClient)
    assert client.model == model


def test_build_model_client_reuses_matching_client():
    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
    )

    client = supervisor.build_model_client(
        supervisor.client.model,
    )

    assert client is supervisor.client


def test_build_model_client_creates_distinct_client():
    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        ),
    )

    client = supervisor.build_model_client(
        "qwen2.5:1.5b",
    )

    assert client is not supervisor.client
    assert client.model == "qwen2.5:1.5b"
    assert supervisor.client.model == "qwen2.5:3b"


def test_model_client_preserves_inference_configuration():
    from src.llm_client import OllamaClient

    original = OllamaClient(
        model="qwen2.5:3b",
        base_url="http://localhost:11434",
        timeout=90,
        max_retries=2,
        num_predict=256,
        num_ctx=4096,
    )

    supervisor = MultiAgentSupervisor(
        client=original,
        routing_policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        ),
    )

    client = supervisor.build_model_client(
        "qwen2.5:1.5b",
    )

    for attribute in (
        "base_url",
        "timeout",
        "max_retries",
        "num_predict",
        "num_ctx",
    ):
        assert getattr(client, attribute) == getattr(
            original,
            attribute,
        )

    assert original.model == "qwen2.5:3b"
    assert client.model == "qwen2.5:1.5b"


def test_model_client_preserves_original_agent_clients():
    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        ),
    )

    original = supervisor.client

    supervisor.build_model_client("qwen2.5:1.5b")

    assert supervisor.client is original
    assert supervisor.evidence_agent.client is original
    assert supervisor.diagnosis_agent.client is original
    assert supervisor.remediation_agent.client is original


@pytest.mark.parametrize(
    "model",
    [
        "unknown",
        "nomic-embed-text:latest",
        "qwen2.5:1.5b-instruct-q8_0",
        "qwen2.5:1.5b-instruct-q5_K_M",
        "",
        " qwen2.5:1.5b",
    ],
)
def test_build_model_client_rejects_unregistered_model(model):
    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
    )

    with pytest.raises(ValueError):
        supervisor.build_model_client(model)


@pytest.mark.parametrize("model", [None, True, 123])
def test_build_model_client_rejects_invalid_model_type(model):
    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
    )

    with pytest.raises(TypeError):
        supervisor.build_model_client(model)


def test_model_client_requires_routing_configuration():
    supervisor = MultiAgentSupervisor()

    with pytest.raises(
        RuntimeError,
        match="routing is not configured",
    ):
        supervisor.build_model_client("qwen2.5:1.5b")


def test_model_client_rejects_custom_client():
    from src.llm_client import OllamaClient

    class CustomClient(OllamaClient):
        pass

    supervisor = MultiAgentSupervisor(
        client=CustomClient(),
        routing_policy=RoutingPolicy(),
    )

    with pytest.raises(
        TypeError,
        match="standard OllamaClient",
    ):
        supervisor.build_model_client("qwen2.5:1.5b")


def test_model_client_rejects_unsupported_context(monkeypatch):
    import src.agents.supervisor as module

    from dataclasses import replace
    from src.model_router import get_model_capability

    capability = replace(
        get_model_capability("qwen2.5:1.5b"),
        supported_context=4096,
    )

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
    )

    monkeypatch.setattr(
        module,
        "get_model_capability",
        lambda model: capability,
    )

    with pytest.raises(
        ValueError,
        match="exceeds registered model capability",
    ):
        supervisor.build_model_client("qwen2.5:1.5b")


def test_model_client_preserves_context_guard():
    from src.llm_client import LLMContextBudgetError

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
    )

    client = supervisor.build_model_client(
        "qwen2.5:1.5b",
    )

    budget = client.available_input_tokens()

    client.validate_context_budget("x" * budget)

    with pytest.raises(LLMContextBudgetError):
        client.validate_context_budget(
            "x" * (budget + 1),
        )


def test_model_client_construction_requires_no_network(
    monkeypatch,
):
    from src.llm_client import OllamaClient

    def forbidden(*args, **kwargs):
        pytest.fail(
            "Client construction must not perform network I/O."
        )

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaRuntimeDiscovery,
        "_fetch",
        forbidden,
    )

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
    )

    for model in ("qwen2.5:1.5b", "qwen2.5:3b"):
        client = supervisor.build_model_client(model)

        assert client.model == model


def test_model_client_construction_does_not_activate_routing(
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail(
            "Client construction must not select a model."
        )

    for method in (
        "select",
        "select_for_prompt",
        "select_eligible",
    ):
        monkeypatch.setattr(
            ModelRouter,
            method,
            forbidden,
        )

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
    )

    client = supervisor.build_model_client(
        "qwen2.5:1.5b",
    )

    assert client.model == "qwen2.5:1.5b"


from src.model_router import (
    RuntimeSnapshot,
    RuntimeDiscoveryError,
    MacOSRuntimeSnapshotProvider,
)


def make_supervisor_runtime_snapshot():
    return RuntimeSnapshot(
        installed_models=(),
        loaded_models=(),
        total_memory_bytes=8589934592,
        memory_free_percent=65,
    )


def test_legacy_supervisor_has_no_runtime_provider():
    supervisor = MultiAgentSupervisor()

    assert supervisor.runtime_snapshot_provider is None


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_configured_supervisor_has_default_provider(mode):
    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(mode=mode),
    )

    assert isinstance(
        supervisor.runtime_snapshot_provider,
        MacOSRuntimeSnapshotProvider,
    )


def test_supervisor_accepts_injected_runtime_provider():
    snapshot = make_supervisor_runtime_snapshot()

    provider = lambda: snapshot

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
        runtime_snapshot_provider=provider,
    )

    assert supervisor.runtime_snapshot_provider is provider
    assert supervisor.get_runtime_snapshot() is snapshot


def test_supervisor_runtime_provider_is_lazy():
    def forbidden():
        pytest.fail("Provider called during initialization.")

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
        runtime_snapshot_provider=forbidden,
    )

    assert supervisor.runtime_snapshot_provider is forbidden


@pytest.mark.parametrize(
    "provider",
    [True, False, {}, 1, "provider"],
)
def test_supervisor_rejects_invalid_runtime_provider(provider):
    with pytest.raises(
        TypeError,
        match="Invalid runtime snapshot provider",
    ):
        MultiAgentSupervisor(
            routing_policy=RoutingPolicy(),
            runtime_snapshot_provider=provider,
        )


def test_runtime_provider_requires_routing_configuration():
    with pytest.raises(ValueError):
        MultiAgentSupervisor(
            runtime_snapshot_provider=lambda: None,
        )


def test_legacy_supervisor_rejects_snapshot_request():
    supervisor = MultiAgentSupervisor()

    with pytest.raises(
        RuntimeError,
        match="routing is not configured",
    ):
        supervisor.get_runtime_snapshot()


@pytest.mark.parametrize(
    "result",
    [None, {}, [], True],
)
def test_supervisor_rejects_invalid_snapshot_result(result):
    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
        runtime_snapshot_provider=lambda: result,
    )

    with pytest.raises(
        RuntimeDiscoveryError,
        match="invalid snapshot",
    ):
        supervisor.get_runtime_snapshot()


def test_supervisor_propagates_runtime_discovery_failure():
    def fail():
        raise RuntimeDiscoveryError("Runtime unavailable.")

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
        runtime_snapshot_provider=fail,
    )

    with pytest.raises(
        RuntimeDiscoveryError,
        match="Runtime unavailable",
    ):
        supervisor.get_runtime_snapshot()


def test_supervisor_requests_fresh_snapshot_each_time():
    calls = []

    def provider():
        snapshot = make_supervisor_runtime_snapshot()
        calls.append(snapshot)
        return snapshot

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
        runtime_snapshot_provider=provider,
    )

    first = supervisor.get_runtime_snapshot()
    second = supervisor.get_runtime_snapshot()

    assert len(calls) == 2
    assert first is not second


def test_supervisor_snapshot_collection_does_not_select_model(
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail("Snapshot collection activated routing.")

    monkeypatch.setattr(
        ModelRouter,
        "select",
        forbidden,
    )

    monkeypatch.setattr(
        ModelRouter,
        "select_eligible",
        forbidden,
    )

    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(),
        runtime_snapshot_provider=make_supervisor_runtime_snapshot,
    )

    assert isinstance(
        supervisor.get_runtime_snapshot(),
        RuntimeSnapshot,
    )


from src.llm_client import (
    OllamaClient,
    LLMAdmissionError,
)

from src.model_router import (
    AgentType,
    MODEL_REGISTRY,
    InstalledModel,
    LoadedModel,
)


def make_gateway_snapshot(
    memory_percent=65,
    loaded_models=(),
    installed_models=None,
):
    if installed_models is None:
        installed_models = tuple(
            InstalledModel(
                model=capability.model,
                digest=capability.expected_digest,
                size_bytes=capability.storage_mb * 1000000,
                quantization=capability.weight_quantization,
                supported_context=capability.supported_context,
            )
            for capability in MODEL_REGISTRY.values()
        )

    return RuntimeSnapshot(
        installed_models=installed_models,
        loaded_models=loaded_models,
        total_memory_bytes=8589934592,
        memory_free_percent=memory_percent,
    )


def make_gateway_supervisor(
    mode=RoutingMode.EXPERIMENTAL,
    provider=make_gateway_snapshot,
    client=None,
):
    return MultiAgentSupervisor(
        client=client,
        routing_policy=RoutingPolicy(mode=mode),
        runtime_snapshot_provider=provider,
    )


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize("agent", list(AgentType))
def test_guarded_client_selects_expected_model(mode, agent):
    supervisor = make_gateway_supervisor(mode=mode)

    client = supervisor.build_guarded_model_client(agent)

    expected = (
        "qwen2.5:1.5b"
        if mode is RoutingMode.EXPERIMENTAL
        and agent is AgentType.DIAGNOSIS
        else "qwen2.5:3b"
    )

    assert client.model == expected
    assert callable(client.admission_guard)
    assert client is not supervisor.client


def test_guarded_client_preserves_shared_client():
    supervisor = make_gateway_supervisor()

    original = supervisor.client

    supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS,
    )

    assert original.admission_guard is None
    assert supervisor.client is original
    assert supervisor.evidence_agent.client is original
    assert supervisor.diagnosis_agent.client is original
    assert supervisor.remediation_agent.client is original


def test_guarded_client_preserves_settings():
    original = OllamaClient(
        timeout=90,
        max_retries=2,
        num_ctx=4096,
        num_predict=256,
    )

    supervisor = make_gateway_supervisor(
        client=original,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS,
    )

    for attribute in (
        "base_url",
        "timeout",
        "max_retries",
        "num_ctx",
        "num_predict",
    ):
        assert getattr(client, attribute) == getattr(
            original,
            attribute,
        )


def test_guarded_client_requires_routing():
    supervisor = MultiAgentSupervisor()

    with pytest.raises(LLMAdmissionError):
        supervisor.build_guarded_model_client(
            AgentType.EVIDENCE,
        )


@pytest.mark.parametrize("agent", [None, True, "diagnosis"])
def test_guarded_client_rejects_invalid_agent(agent):
    supervisor = make_gateway_supervisor()

    with pytest.raises(TypeError):
        supervisor.build_guarded_model_client(agent)


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://example.com:11434",
        "http://localhost:8080",
        "https://localhost:11434",
        "http://127.0.0.1:11434",
    ],
)
def test_guarded_client_rejects_unverified_endpoint(endpoint):
    supervisor = make_gateway_supervisor(
        client=OllamaClient(base_url=endpoint),
    )

    with pytest.raises(
        LLMAdmissionError,
        match="local Ollama endpoint",
    ):
        supervisor.build_guarded_model_client(
            AgentType.EVIDENCE,
        )


def test_guarded_client_preserves_existing_admission_policy():
    original = OllamaClient(
        admission_guard=lambda prompt: None,
    )

    supervisor = make_gateway_supervisor(
        client=original,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="cannot be replaced",
    ):
        supervisor.build_guarded_model_client(
            AgentType.DIAGNOSIS,
        )


def test_guarded_client_construction_is_lazy():
    def forbidden():
        pytest.fail("Construction performed runtime discovery.")

    supervisor = make_gateway_supervisor(
        provider=forbidden,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    assert callable(client.admission_guard)


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize("agent", list(AgentType))
def test_guarded_client_accepts_eligible_prompt(mode, agent):
    supervisor = make_gateway_supervisor(mode=mode)

    client = supervisor.build_guarded_model_client(agent)

    client.admission_guard(
        "Complete investigation prompt.",
    )


@pytest.mark.parametrize("memory_percent", [0, 10, 24, None])
def test_guarded_client_rejects_low_memory(memory_percent):
    supervisor = make_gateway_supervisor(
        provider=lambda: make_gateway_snapshot(
            memory_percent=memory_percent,
        ),
    )

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="resource_constraint",
    ):
        client.admission_guard("Complete prompt.")


def test_guarded_client_rejects_unavailable_model():
    supervisor = make_gateway_supervisor(
        provider=lambda: make_gateway_snapshot(
            installed_models=(),
        ),
    )

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="model_unavailable",
    ):
        client.admission_guard("Complete prompt.")


def test_guarded_client_rejects_identity_mismatch():
    from dataclasses import replace

    snapshot = make_gateway_snapshot()

    installed = tuple(
        replace(model, digest="0" * 64)
        if model.model == "qwen2.5:3b"
        else model
        for model in snapshot.installed_models
    )

    supervisor = make_gateway_supervisor(
        provider=lambda: make_gateway_snapshot(
            installed_models=installed,
        ),
    )

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="model_identity_mismatch",
    ):
        client.admission_guard("Complete prompt.")


def test_guarded_client_rejects_other_resident_model():
    capability = MODEL_REGISTRY["qwen2.5:3b"]

    loaded = LoadedModel(
        model=capability.model,
        digest=capability.expected_digest,
        size_bytes=2318747565,
        size_vram_bytes=2318747565,
        context_length=8192,
    )

    supervisor = make_gateway_supervisor(
        provider=lambda: make_gateway_snapshot(
            loaded_models=(loaded,),
        ),
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="resource_constraint",
    ):
        client.admission_guard("Complete prompt.")


def test_guarded_client_rejects_stale_snapshot():
    import time
    from dataclasses import replace

    supervisor = make_gateway_supervisor(
        provider=lambda: replace(
            make_gateway_snapshot(),
            captured_at=time.monotonic() - 60,
        ),
    )

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="resource_constraint",
    ):
        client.admission_guard("Complete prompt.")


def test_guarded_client_rejects_oversized_prompt():
    supervisor = make_gateway_supervisor()

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="context_budget_exceeded",
    ):
        client.admission_guard(
            "x" * (client.available_input_tokens() + 1),
        )


def test_guarded_client_handles_discovery_failure():
    def fail():
        raise RuntimeDiscoveryError("Unavailable.")

    supervisor = make_gateway_supervisor(provider=fail)

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="Runtime discovery unavailable",
    ):
        client.admission_guard("Complete prompt.")


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("model", "qwen2.5:1.5b"),
        ("base_url", "http://example.com:11434"),
        ("num_ctx", 4096),
        ("num_predict", 256),
    ],
)
def test_guarded_client_rejects_configuration_changes(
    attribute,
    value,
):
    supervisor = make_gateway_supervisor()

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    setattr(client, attribute, value)

    with pytest.raises(
        LLMAdmissionError,
        match="configuration changed",
    ):
        client.admission_guard("Complete prompt.")


def test_guarded_client_rejects_router_replacement():
    supervisor = make_gateway_supervisor()

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    supervisor.model_router = ModelRouter(
        policy=RoutingPolicy(),
    )

    with pytest.raises(
        LLMAdmissionError,
        match="routing configuration changed",
    ):
        client.admission_guard("Complete prompt.")


def test_guarded_client_collects_fresh_runtime_each_attempt():
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    client.admission_guard("Initial prompt.")
    client.admission_guard("Recovery prompt.")

    assert len(snapshots) == 2
    assert snapshots[0] is not snapshots[1]


def test_guarded_client_does_not_fallback():
    supervisor = make_gateway_supervisor(
        provider=lambda: make_gateway_snapshot(
            memory_percent=10,
        ),
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS,
    )

    with pytest.raises(LLMAdmissionError):
        client.admission_guard("Complete prompt.")

    assert client.model == "qwen2.5:1.5b"
    assert supervisor.client.model == "qwen2.5:3b"


from pydantic import BaseModel


class GatewayTransportResponse(BaseModel):
    answer: str


def mock_gateway_transport(monkeypatch, responses):
    import io
    import json
    import urllib.request

    requests = []
    remaining = iter(responses)

    class MockOpener:
        def open(self, request, **kwargs):
            payload = json.loads(
                request.data.decode("utf-8")
            )

            requests.append(payload)

            response = next(remaining)

            return io.BytesIO(
                json.dumps(response).encode("utf-8")
            )

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *args: MockOpener(),
    )

    return requests


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize("agent", list(AgentType))
def test_gateway_transport_success(
    monkeypatch,
    mode,
    agent,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        mode=mode,
        provider=provider,
    )

    client = supervisor.build_guarded_model_client(agent)

    requests = mock_gateway_transport(
        monkeypatch,
        [{
            "done": True,
            "response": '{"answer": "success"}',
        }],
    )

    prompt = "Complete investigation prompt."

    result = client.generate_structured(
        prompt,
        GatewayTransportResponse,
    )

    assert result.answer == "success"
    assert len(snapshots) == 1
    assert len(requests) == 1
    assert requests[0]["model"] == client.model
    assert requests[0]["prompt"] == prompt

    assert requests[0]["options"]["num_ctx"] == client.num_ctx
    assert requests[0]["options"]["num_predict"] == client.num_predict


def test_gateway_transport_blocks_initial_rejection(monkeypatch):
    supervisor = make_gateway_supervisor(
        provider=lambda: make_gateway_snapshot(
            memory_percent=10,
        ),
    )

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    with pytest.raises(
        LLMAdmissionError,
        match="resource_constraint",
    ):
        client.generate_structured(
            "Complete prompt.",
            GatewayTransportResponse,
        )

    assert requests == []


def test_gateway_transport_revalidates_retry(monkeypatch):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": "invalid JSON",
            },
            {
                "done": True,
                "response": '{"answer": "recovered"}',
            },
        ],
    )

    result = client.generate_structured(
        "Complete prompt.",
        GatewayTransportResponse,
    )

    assert result.answer == "recovered"
    assert len(snapshots) == 2
    assert len(requests) == 2
    assert snapshots[0] is not snapshots[1]

    assert all(
        request["model"] == "qwen2.5:1.5b"
        for request in requests
    )


def test_gateway_transport_rejects_retry_after_resource_change(
    monkeypatch,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot(
            memory_percent=65 if not snapshots else 10,
        )

        snapshots.append(snapshot)

        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [{
            "done": True,
            "response": "invalid JSON",
        }],
    )

    with pytest.raises(
        LLMAdmissionError,
        match="resource_constraint",
    ):
        client.generate_structured(
            "Complete prompt.",
            GatewayTransportResponse,
        )

    assert len(snapshots) == 2
    assert len(requests) == 1
    assert client.model == "qwen2.5:1.5b"


def test_gateway_transport_protects_separate_recovery_prompt(
    monkeypatch,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": '{"answer": "initial"}',
            },
            {
                "done": True,
                "response": '{"answer": "recovered"}',
            },
        ],
    )

    for prompt in (
        "Initial evidence prompt.",
        "Evidence recovery prompt.",
    ):
        client.generate_structured(
            prompt,
            GatewayTransportResponse,
        )

    assert len(snapshots) == 2

    assert [
        request["prompt"]
        for request in requests
    ] == [
        "Initial evidence prompt.",
        "Evidence recovery prompt.",
    ]


def test_gateway_transport_blocks_direct_request(monkeypatch):
    supervisor = make_gateway_supervisor(
        provider=lambda: make_gateway_snapshot(
            installed_models=(),
        ),
    )

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    with pytest.raises(
        LLMAdmissionError,
        match="model_unavailable",
    ):
        client._request(
            "Direct request prompt.",
            GatewayTransportResponse,
        )

    assert requests == []


def test_evidence_routing_preserves_legacy_agent():
    supervisor = MultiAgentSupervisor()

    assert (
        supervisor.get_evidence_agent()
        is supervisor.evidence_agent
    )


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_evidence_routing_constructs_guarded_agent(mode):
    supervisor = make_gateway_supervisor(mode=mode)

    agent = supervisor.get_evidence_agent()

    assert type(agent) is type(supervisor.evidence_agent)
    assert agent is not supervisor.evidence_agent
    assert agent.client is not supervisor.client
    assert agent.client.model == "qwen2.5:3b"
    assert callable(agent.client.admission_guard)


def test_evidence_routing_preserves_original_client():
    supervisor = make_gateway_supervisor()

    original_agent = supervisor.evidence_agent
    original_client = supervisor.client

    supervisor.get_evidence_agent()

    assert supervisor.evidence_agent is original_agent
    assert supervisor.client is original_client
    assert original_agent.client is original_client
    assert original_client.admission_guard is None


def test_evidence_routing_rejects_custom_agent():
    from unittest.mock import Mock

    supervisor = make_gateway_supervisor()
    supervisor.evidence_agent = Mock()

    with pytest.raises(
        LLMAdmissionError,
        match="Custom evidence agents",
    ):
        supervisor.get_evidence_agent()


def test_evidence_routing_rejects_different_agent_client():
    supervisor = make_gateway_supervisor()

    supervisor.evidence_agent.client = OllamaClient()

    with pytest.raises(
        LLMAdmissionError,
        match="Custom evidence agents",
    ):
        supervisor.get_evidence_agent()


def test_evidence_routing_agent_construction_is_lazy():
    def forbidden():
        pytest.fail("Agent construction collected runtime metadata.")

    supervisor = make_gateway_supervisor(
        provider=forbidden,
    )

    agent = supervisor.get_evidence_agent()

    assert callable(agent.client.admission_guard)


def test_evidence_routing_clients_are_isolated():
    supervisor = make_gateway_supervisor()

    first = supervisor.get_evidence_agent()
    second = supervisor.get_evidence_agent()

    assert first is not second
    assert first.client is not second.client


def test_evidence_routing_rejects_remote_endpoint():
    supervisor = make_gateway_supervisor(
        client=OllamaClient(
            base_url="http://example.com:11434",
        ),
    )

    with pytest.raises(
        LLMAdmissionError,
        match="local Ollama endpoint",
    ):
        supervisor.get_evidence_agent()


def test_evidence_routing_respects_static_model_override():
    supervisor = MultiAgentSupervisor(
        routing_policy=RoutingPolicy(
            mode=RoutingMode.STATIC,
            default_model="qwen2.5:1.5b",
        ),
        runtime_snapshot_provider=make_gateway_snapshot,
    )

    agent = supervisor.get_evidence_agent()

    assert agent.client.model == "qwen2.5:1.5b"
    assert supervisor.client.model == "qwen2.5:3b"


def make_evidence_routing_state(incident):
    return {
        "incident": incident,
        "request_id": "routing-test",
        "agent_trace": [],
        "agent_errors": [],
    }


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_evidence_node_routing_uses_guarded_agent(
    monkeypatch,
    mode,
):
    supervisor = make_gateway_supervisor(mode=mode)

    original = supervisor.evidence_agent
    routed = supervisor.get_evidence_agent()

    resolved = []

    def resolve():
        resolved.append(routed)
        return routed

    monkeypatch.setattr(
        supervisor,
        "get_evidence_agent",
        resolve,
    )

    assert supervisor.get_evidence_agent() is routed
    assert routed is not original
    assert callable(routed.client.admission_guard)
    assert original.client.admission_guard is None




def test_evidence_routing_rejection_propagates(
    monkeypatch,
):
    supervisor = make_gateway_supervisor(
        provider=lambda: make_gateway_snapshot(
            memory_percent=10,
        ),
    )

    agent = supervisor.get_evidence_agent()

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    with pytest.raises(
        LLMAdmissionError,
        match="resource_constraint",
    ):
        agent.client.generate_structured(
            "Evidence admission rejection test.",
            GatewayTransportResponse,
        )

    assert requests == []
    assert supervisor.client.admission_guard is None


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_evidence_boundary_executes_guarded_node(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
    mode,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        mode=mode,
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": evidence.model_dump_json(),
            },
            {
                "done": True,
                "response": diagnosis.model_dump_json(),
            },
            {
                "done": True,
                "response": remediation.model_dump_json(),
            },
        ],
    )

    result = supervisor.run(incident)

    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis

    assert result["status"] == "completed"
    assert result["failed_agent"] is None

    assert result["executed_agents"] == [
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    ]

    assert result["skipped_agents"] == []

    assert result["remediation"] == remediation

    assert len(snapshots) == 3
    assert len(requests) == 3

    assert requests[0]["model"] == "qwen2.5:3b"

    assert requests[0]["prompt"] == (
        EvidenceAgent.build_prompt(incident)
    )

    assert supervisor.client.admission_guard is None

    assert result["status"] == "completed"
    assert result["remediation"] == remediation


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_evidence_boundary_rejection_stops_graph(
    monkeypatch,
    incident,
    mode,
):
    supervisor = make_gateway_supervisor(
        mode=mode,
        provider=lambda: make_gateway_snapshot(
            memory_percent=10,
        ),
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "evidence_agent"

    assert result["executed_agents"] == [
        "evidence_agent",
    ]

    assert result["skipped_agents"] == [
        "diagnosis_agent",
        "remediation_agent",
    ]

    assert result["remediation"].suggestions == []
    assert requests == []

    assert "resource_constraint" not in result["error"]


def test_evidence_boundary_recovery_executes_guarded_node(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    empty = evidence.model_copy(
        update={"observations": []},
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": empty.model_dump_json(),
            },
            {
                "done": True,
                "response": evidence.model_dump_json(),
            },
            {
                "done": True,
                "response": diagnosis.model_dump_json(),
            },
            {
                "done": True,
                "response": remediation.model_dump_json(),
            },
        ],
    )

    result = supervisor.run(incident)

    assert result["evidence"] == evidence
    assert result["failed_agent"] is None

    assert len(snapshots) == 4

    assert [
        request["prompt"]
        for request in requests[:2]
    ] == [
        EvidenceAgent.build_prompt(incident),
        EvidenceAgent.build_recovery_prompt(incident),
    ]

    assert result["status"] == "completed"
    assert result["remediation"] == remediation


def test_evidence_boundary_recovery_rejection_stops_graph(
    monkeypatch,
    incident,
    evidence,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot(
            memory_percent=65 if not snapshots else 10,
        )

        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    empty = evidence.model_copy(
        update={"observations": []},
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [{
            "done": True,
            "response": empty.model_dump_json(),
        }],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "evidence_agent"

    assert result["skipped_agents"] == [
        "diagnosis_agent",
        "remediation_agent",
    ]

    assert result["remediation"].suggestions == []
    assert len(snapshots) == 2
    assert len(requests) == 1


def test_evidence_boundary_blocks_custom_agent(
    monkeypatch,
    incident,
    agents,
):
    supervisor = MultiAgentSupervisor(
        evidence_agent=agents["evidence"],
        routing_policy=RoutingPolicy(),
        runtime_snapshot_provider=make_gateway_snapshot,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "evidence_agent"

    agents["evidence"].run.assert_not_called()

    assert requests == []




def test_diagnosis_routing_preserves_legacy_agent():
    supervisor = MultiAgentSupervisor()

    assert (
        supervisor.get_diagnosis_agent()
        is supervisor.diagnosis_agent
    )


@pytest.mark.parametrize(
    "mode,expected_model",
    [
        (RoutingMode.STATIC, "qwen2.5:3b"),
        (RoutingMode.EXPERIMENTAL, "qwen2.5:1.5b"),
    ],
)
def test_diagnosis_routing_selects_expected_model(
    mode,
    expected_model,
):
    supervisor = make_gateway_supervisor(mode=mode)

    agent = supervisor.get_diagnosis_agent()

    assert type(agent) is DiagnosisAgent
    assert agent.client.model == expected_model
    assert callable(agent.client.admission_guard)

    assert agent is not supervisor.diagnosis_agent
    assert agent.client is not supervisor.client


def test_diagnosis_routing_preserves_original_client():
    supervisor = make_gateway_supervisor()

    original = supervisor.diagnosis_agent

    supervisor.get_diagnosis_agent()

    assert supervisor.diagnosis_agent is original
    assert original.client is supervisor.client
    assert original.client.admission_guard is None
    assert original.client.model == "qwen2.5:3b"


def test_diagnosis_routing_rejects_custom_agent():
    supervisor = make_gateway_supervisor()

    supervisor.diagnosis_agent = Mock()

    with pytest.raises(
        LLMAdmissionError,
        match="Custom diagnosis agents",
    ):
        supervisor.get_diagnosis_agent()


def test_diagnosis_routing_rejects_different_client():
    supervisor = make_gateway_supervisor()

    supervisor.diagnosis_agent.client = OllamaClient()

    with pytest.raises(
        LLMAdmissionError,
        match="Custom diagnosis agents",
    ):
        supervisor.get_diagnosis_agent()


def test_diagnosis_routing_construction_is_lazy():
    def forbidden():
        pytest.fail("Construction collected runtime metadata.")

    supervisor = make_gateway_supervisor(
        provider=forbidden,
    )

    agent = supervisor.get_diagnosis_agent()

    assert callable(agent.client.admission_guard)


def test_diagnosis_routing_clients_are_isolated():
    supervisor = make_gateway_supervisor()

    first = supervisor.get_diagnosis_agent()
    second = supervisor.get_diagnosis_agent()

    assert first is not second
    assert first.client is not second.client


@pytest.mark.parametrize(
    "mode,expected_models",
    [
        (
            RoutingMode.STATIC,
            ["qwen2.5:3b", "qwen2.5:3b"],
        ),
        (
            RoutingMode.EXPERIMENTAL,
            ["qwen2.5:3b", "qwen2.5:1.5b"],
        ),
    ],
)
def test_diagnosis_routing_graph_execution(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
    mode,
    expected_models,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        mode=mode,
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": evidence.model_dump_json(),
            },
            {
                "done": True,
                "response": diagnosis.model_dump_json(),
            },
            {
                "done": True,
                "response": remediation.model_dump_json(),
            },
        ],
    )

    result = supervisor.run(incident)

    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis

    assert result["status"] == "completed"
    assert result["failed_agent"] is None

    assert [
        request["model"]
        for request in requests
    ] == expected_models + ["qwen2.5:3b"]

    assert len(snapshots) == 3

    assert "Connection pool reached capacity." in (
        requests[1]["prompt"]
    )

    assert supervisor.client.admission_guard is None

    assert result["status"] == "completed"
    assert result["remediation"] == remediation


def test_diagnosis_routing_rejection_stops_graph(
    monkeypatch,
    incident,
    evidence,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot(
            memory_percent=65 if not snapshots else 10,
        )

        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [{
            "done": True,
            "response": evidence.model_dump_json(),
        }],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "diagnosis_agent"
    assert result["evidence"] == evidence

    assert result["skipped_agents"] == [
        "remediation_agent",
    ]

    assert result["remediation"].suggestions == []
    assert len(snapshots) == 2
    assert len(requests) == 1


def test_diagnosis_routing_rejects_resident_evidence_model(
    monkeypatch,
    incident,
    evidence,
):
    snapshots = []

    capability = MODEL_REGISTRY["qwen2.5:3b"]

    resident = LoadedModel(
        model=capability.model,
        digest=capability.expected_digest,
        size_bytes=2318747565,
        size_vram_bytes=2318747565,
        context_length=8192,
    )

    def provider():
        snapshot = make_gateway_snapshot(
            loaded_models=(
                (resident,) if snapshots else ()
            ),
        )

        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [{
            "done": True,
            "response": evidence.model_dump_json(),
        }],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "diagnosis_agent"
    assert result["evidence"] == evidence

    assert len(snapshots) == 2
    assert len(requests) == 1

    assert requests[0]["model"] == "qwen2.5:3b"


def test_diagnosis_routing_revalidates_retry(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": evidence.model_dump_json(),
            },
            {
                "done": True,
                "response": "invalid JSON",
            },
            {
                "done": True,
                "response": diagnosis.model_dump_json(),
            },
            {
                "done": True,
                "response": remediation.model_dump_json(),
            },
        ],
    )

    result = supervisor.run(incident)

    assert result["diagnosis"] == diagnosis
    assert result["failed_agent"] is None

    assert len(snapshots) == 4

    assert [
        request["model"]
        for request in requests
    ] == [
        "qwen2.5:3b",
        "qwen2.5:1.5b",
        "qwen2.5:1.5b",
        "qwen2.5:3b",
    ]

    assert requests[1]["prompt"] == requests[2]["prompt"]

    assert result["status"] == "completed"
    assert result["remediation"] == remediation


def test_diagnosis_routing_blocks_custom_agent_execution(
    monkeypatch,
    incident,
    evidence,
    agents,
):
    supervisor = MultiAgentSupervisor(
        diagnosis_agent=agents["diagnosis"],
        routing_policy=RoutingPolicy(),
        runtime_snapshot_provider=make_gateway_snapshot,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [{
            "done": True,
            "response": evidence.model_dump_json(),
        }],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "diagnosis_agent"
    assert result["evidence"] == evidence

    agents["diagnosis"].run.assert_not_called()

    assert len(requests) == 1


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_diagnosis_security_rejects_unsupported_reference(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    mode,
):
    supervisor = make_gateway_supervisor(mode=mode)

    invalid_hypothesis = diagnosis.hypotheses[0].model_copy(
        update={
            "supporting_evidence_ids": ["E999"],
        },
    )

    invalid = diagnosis.model_copy(
        update={
            "hypotheses": [invalid_hypothesis],
        },
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": evidence.model_dump_json(),
            },
            {
                "done": True,
                "response": invalid.model_dump_json(),
            },
        ],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "diagnosis_agent"
    assert result["evidence"] == evidence

    assert result["skipped_agents"] == [
        "remediation_agent",
    ]

    assert result["remediation"].suggestions == []
    assert len(requests) == 2


def test_diagnosis_security_rejects_retry_after_resource_change(
    monkeypatch,
    incident,
    evidence,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot(
            memory_percent=65 if len(snapshots) < 2 else 10,
        )

        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": evidence.model_dump_json(),
            },
            {
                "done": True,
                "response": "invalid JSON",
            },
        ],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "diagnosis_agent"
    assert result["evidence"] == evidence

    assert len(snapshots) == 3
    assert len(requests) == 2

    assert [
        request["model"]
        for request in requests
    ] == [
        "qwen2.5:3b",
        "qwen2.5:1.5b",
    ]

    assert result["remediation"].suggestions == []


def test_diagnosis_security_rejects_identity_change(
    monkeypatch,
    incident,
    evidence,
):
    from dataclasses import replace

    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()

        if snapshots:
            installed = tuple(
                replace(model, digest="0" * 64)
                if model.model == "qwen2.5:1.5b"
                else model
                for model in snapshot.installed_models
            )

            snapshot = replace(
                snapshot,
                installed_models=installed,
            )

        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [{
            "done": True,
            "response": evidence.model_dump_json(),
        }],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "diagnosis_agent"
    assert result["evidence"] == evidence

    assert len(snapshots) == 2
    assert len(requests) == 1

    assert result["remediation"].suggestions == []


def test_diagnosis_security_rejects_unavailable_model(
    monkeypatch,
    incident,
    evidence,
):
    snapshot = make_gateway_snapshot()

    installed = tuple(
        model
        for model in snapshot.installed_models
        if model.model != "qwen2.5:1.5b"
    )

    supervisor = make_gateway_supervisor(
        provider=lambda: make_gateway_snapshot(
            installed_models=installed,
        ),
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [{
            "done": True,
            "response": evidence.model_dump_json(),
        }],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "diagnosis_agent"
    assert result["evidence"] == evidence

    assert len(requests) == 1
    assert result["remediation"].suggestions == []


def test_diagnosis_security_preserves_context_budget(
    monkeypatch,
):
    supervisor = make_gateway_supervisor()

    agent = supervisor.get_diagnosis_agent()

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    with pytest.raises(LLMContextBudgetError):
        agent.client.generate_structured(
            "x" * (
                agent.client.available_input_tokens() + 1
            ),
            DiagnosisAgentOutput,
        )

    assert requests == []


def test_diagnosis_security_preserves_sanitized_failure(
    monkeypatch,
    incident,
    evidence,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()

        if snapshots:
            raise RuntimeDiscoveryError(
                "PRIVATE_RUNTIME_DETAILS_XYZ987"
            )

        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [{
            "done": True,
            "response": evidence.model_dump_json(),
        }],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "diagnosis_agent"

    assert "PRIVATE_RUNTIME_DETAILS_XYZ987" not in (
        result["error"]
    )

    assert result["evidence"] == evidence
    assert len(requests) == 1


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_diagnosis_memory_routed_prompt_isolation(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
    runtime_working_memory,
    mode,
):
    supervisor = make_gateway_supervisor(mode=mode)

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": evidence.model_dump_json(),
            },
            {
                "done": True,
                "response": diagnosis.model_dump_json(),
            },
            {
                "done": True,
                "response": remediation.model_dump_json(),
            },
        ],
    )

    result = supervisor.run(
        incident,
        working_memory=runtime_working_memory,
    )

    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis
    assert result["failed_agent"] is None

    assert len(requests) == 3

    evidence_prompt = requests[0]["prompt"]
    diagnosis_prompt = requests[1]["prompt"]

    expected_model = (
        "qwen2.5:1.5b"
        if mode is RoutingMode.EXPERIMENTAL
        else "qwen2.5:3b"
    )

    assert requests[1]["model"] == expected_model

    # Evidence must not receive historical memory.
    assert "Unreleased database connections." not in evidence_prompt
    assert "Correct connection lifecycle management." not in evidence_prompt
    assert "EPISODIC HISTORICAL MEMORY:" not in evidence_prompt

    # Diagnosis receives only the permitted historical context.
    assert "EPISODIC HISTORICAL MEMORY:" in diagnosis_prompt
    assert "historical_only_not_current_evidence" in diagnosis_prompt
    assert '"historical_reference":"M1"' in diagnosis_prompt
    assert '"service_name":"database"' in diagnosis_prompt
    assert '"historical_symptoms":"Connection pool exhaustion."' in diagnosis_prompt
    assert '"historical_root_cause":"Unreleased database connections."' in diagnosis_prompt

    # Historical resolution must not reach the model.
    assert '"historical_resolution"' not in diagnosis_prompt
    assert "Correct connection lifecycle management." not in diagnosis_prompt

    # Internal verification metadata must remain excluded.
    assert '"verified_by"' not in diagnosis_prompt
    assert "test_reviewer" not in diagnosis_prompt
    assert "Connection release metrics confirmed." not in diagnosis_prompt

    assert result["status"] == "completed"
    assert result["remediation"] == remediation


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_diagnosis_memory_routed_empty_context(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
    mode,
):
    supervisor = make_gateway_supervisor(mode=mode)

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": evidence.model_dump_json(),
            },
            {
                "done": True,
                "response": diagnosis.model_dump_json(),
            },
            {
                "done": True,
                "response": remediation.model_dump_json(),
            },
        ],
    )

    result = supervisor.run(
        incident,
        working_memory=initialize_working_memory(),
    )

    assert result["diagnosis"] == diagnosis
    assert result["historical_memories"] == []
    assert len(requests) == 3

    assert (
        "EPISODIC HISTORICAL MEMORY:"
        not in requests[1]["prompt"]
    )

    assert result["status"] == "completed"
    assert result["remediation"] == remediation


def test_diagnosis_memory_routed_request_isolation(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
    runtime_working_memory,
):
    supervisor = make_gateway_supervisor()

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": output.model_dump_json(),
            }
            for output in (
                evidence,
                diagnosis,
                remediation,
                evidence,
                diagnosis,
                remediation,
            )
        ],
    )

    first = supervisor.run(
        incident,
        working_memory=runtime_working_memory,
    )

    second = supervisor.run(
        incident,
        working_memory=initialize_working_memory(),
    )

    assert first["diagnosis"] == diagnosis
    assert second["diagnosis"] == diagnosis

    assert len(first["historical_memories"]) == 1
    assert second["historical_memories"] == []

    assert len(requests) == 6

    assert (
        "Unreleased database connections."
        in requests[1]["prompt"]
    )

    assert (
        "Unreleased database connections."
        not in requests[4]["prompt"]
    )

    assert (
        "EPISODIC HISTORICAL MEMORY:"
        not in requests[4]["prompt"]
    )

    assert supervisor.client.admission_guard is None

    assert first["status"] == "completed"
    assert second["status"] == "completed"
    assert first["remediation"] == remediation
    assert second["remediation"] == remediation


def test_remediation_routing_preserves_legacy_agent():
    supervisor = MultiAgentSupervisor()

    assert (
        supervisor.get_remediation_agent()
        is supervisor.remediation_agent
    )


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_remediation_routing_selects_expected_model(mode):
    supervisor = make_gateway_supervisor(mode=mode)

    agent = supervisor.get_remediation_agent()

    assert type(agent) is RemediationAgent
    assert agent.client.model == "qwen2.5:3b"
    assert callable(agent.client.admission_guard)

    assert agent is not supervisor.remediation_agent
    assert agent.client is not supervisor.client


def test_remediation_routing_preserves_original_client():
    supervisor = make_gateway_supervisor()

    original = supervisor.remediation_agent

    supervisor.get_remediation_agent()

    assert supervisor.remediation_agent is original
    assert original.client is supervisor.client
    assert original.client.admission_guard is None


def test_remediation_routing_rejects_custom_agent():
    supervisor = make_gateway_supervisor()

    supervisor.remediation_agent = Mock()

    with pytest.raises(
        LLMAdmissionError,
        match="Custom remediation agents",
    ):
        supervisor.get_remediation_agent()


def test_remediation_routing_rejects_different_client():
    supervisor = make_gateway_supervisor()

    supervisor.remediation_agent.client = OllamaClient()

    with pytest.raises(
        LLMAdmissionError,
        match="Custom remediation agents",
    ):
        supervisor.get_remediation_agent()


def test_remediation_routing_construction_is_lazy():
    def forbidden():
        pytest.fail("Unexpected runtime discovery.")

    supervisor = make_gateway_supervisor(
        provider=forbidden,
    )

    agent = supervisor.get_remediation_agent()

    assert callable(agent.client.admission_guard)


def test_remediation_routing_clients_are_isolated():
    supervisor = make_gateway_supervisor()

    first = supervisor.get_remediation_agent()
    second = supervisor.get_remediation_agent()

    assert first is not second
    assert first.client is not second.client


@pytest.mark.parametrize(
    "mode,expected_models",
    [
        (
            RoutingMode.STATIC,
            ["qwen2.5:3b"] * 3,
        ),
        (
            RoutingMode.EXPERIMENTAL,
            [
                "qwen2.5:3b",
                "qwen2.5:1.5b",
                "qwen2.5:3b",
            ],
        ),
    ],
)
def test_remediation_routing_complete_graph(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
    mode,
    expected_models,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        mode=mode,
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": output.model_dump_json(),
            }
            for output in (
                evidence,
                diagnosis,
                remediation,
            )
        ],
    )

    result = supervisor.run(incident)

    assert result["status"] == "completed"
    assert result["failed_agent"] is None
    assert result["error"] is None

    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis
    assert result["remediation"] == remediation

    assert result["executed_agents"] == [
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    ]

    assert result["skipped_agents"] == []

    assert [
        request["model"]
        for request in requests
    ] == expected_models

    assert len(snapshots) == 3

    assert all(
        suggestion.requires_human_approval
        for suggestion in result["remediation"].suggestions
    )

    assert supervisor.client.admission_guard is None


def test_remediation_routing_rejection_preserves_outputs(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot(
            memory_percent=65 if len(snapshots) < 2 else 10,
        )

        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": output.model_dump_json(),
            }
            for output in (evidence, diagnosis)
        ],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "remediation_agent"

    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis
    assert result["remediation"].suggestions == []

    assert len(snapshots) == 3
    assert len(requests) == 2


def test_remediation_routing_rejects_resident_diagnosis_model(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
):
    snapshots = []

    capability = MODEL_REGISTRY["qwen2.5:1.5b"]

    resident = LoadedModel(
        model=capability.model,
        digest=capability.expected_digest,
        size_bytes=1367049502,
        size_vram_bytes=1367049502,
        context_length=8192,
    )

    def provider():
        snapshot = make_gateway_snapshot(
            loaded_models=(
                (resident,) if len(snapshots) >= 2 else ()
            ),
        )

        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": output.model_dump_json(),
            }
            for output in (evidence, diagnosis)
        ],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "remediation_agent"
    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis
    assert result["remediation"].suggestions == []

    assert len(snapshots) == 3
    assert len(requests) == 2


def test_remediation_routing_blocks_custom_agent_execution(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    agents,
):
    supervisor = MultiAgentSupervisor(
        remediation_agent=agents["remediation"],
        routing_policy=RoutingPolicy(),
        runtime_snapshot_provider=make_gateway_snapshot,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": output.model_dump_json(),
            }
            for output in (evidence, diagnosis)
        ],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "remediation_agent"

    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis

    agents["remediation"].run.assert_not_called()

    assert len(requests) == 2


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize(
    "invalid_field,invalid_value",
    [
        ("supporting_evidence_ids", ["E999"]),
        ("related_hypothesis_id", "H999"),
    ],
)
def test_remediation_security_rejects_invalid_references(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
    mode,
    invalid_field,
    invalid_value,
):
    supervisor = make_gateway_supervisor(mode=mode)

    invalid_suggestion = remediation.suggestions[0].model_copy(
        update={invalid_field: invalid_value},
    )

    invalid = remediation.model_copy(
        update={"suggestions": [invalid_suggestion]},
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": output.model_dump_json(),
            }
            for output in (
                evidence,
                diagnosis,
                invalid,
            )
        ],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "remediation_agent"
    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis
    assert result["remediation"].suggestions == []

    assert len(requests) == 3


def test_remediation_security_revalidates_retry(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": evidence.model_dump_json(),
            },
            {
                "done": True,
                "response": diagnosis.model_dump_json(),
            },
            {
                "done": True,
                "response": "invalid JSON",
            },
            {
                "done": True,
                "response": remediation.model_dump_json(),
            },
        ],
    )

    result = supervisor.run(incident)

    assert result["status"] == "completed"
    assert result["remediation"] == remediation

    assert len(snapshots) == 4
    assert len(requests) == 4

    assert [
        request["model"]
        for request in requests
    ] == [
        "qwen2.5:3b",
        "qwen2.5:1.5b",
        "qwen2.5:3b",
        "qwen2.5:3b",
    ]

    assert requests[2]["prompt"] == requests[3]["prompt"]


def test_remediation_security_rejects_retry_resource_change(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot(
            memory_percent=65 if len(snapshots) < 3 else 10,
        )

        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": evidence.model_dump_json(),
            },
            {
                "done": True,
                "response": diagnosis.model_dump_json(),
            },
            {
                "done": True,
                "response": "invalid JSON",
            },
        ],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "remediation_agent"

    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis
    assert result["remediation"].suggestions == []

    assert len(snapshots) == 4
    assert len(requests) == 3


def test_remediation_security_preserves_context_budget(
    monkeypatch,
):
    supervisor = make_gateway_supervisor()

    agent = supervisor.get_remediation_agent()

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    with pytest.raises(LLMContextBudgetError):
        agent.client.generate_structured(
            "x" * (
                agent.client.available_input_tokens() + 1
            ),
            RemediationAgentOutput,
        )

    assert requests == []


def test_remediation_security_sanitizes_discovery_failure(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
):
    snapshots = []

    def provider():
        if len(snapshots) == 2:
            raise RuntimeDiscoveryError(
                "PRIVATE_REMEDIATION_RUNTIME_XYZ987"
            )

        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": output.model_dump_json(),
            }
            for output in (evidence, diagnosis)
        ],
    )

    result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "remediation_agent"

    assert "PRIVATE_REMEDIATION_RUNTIME_XYZ987" not in (
        result["error"]
    )

    assert result["evidence"] == evidence
    assert result["diagnosis"] == diagnosis
    assert result["remediation"].suggestions == []

    assert len(requests) == 2


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_remediation_memory_routed_access_boundary(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
    runtime_working_memory,
    mode,
):
    supervisor = make_gateway_supervisor(mode=mode)

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": output.model_dump_json(),
            }
            for output in (
                evidence,
                diagnosis,
                remediation,
            )
        ],
    )

    result = supervisor.run(
        incident,
        working_memory=runtime_working_memory,
    )

    assert result["status"] == "completed"
    assert result["remediation"] == remediation
    assert len(requests) == 3

    evidence_prompt = requests[0]["prompt"]
    diagnosis_prompt = requests[1]["prompt"]
    remediation_prompt = requests[2]["prompt"]

    resolution = "Correct connection lifecycle management."
    root_cause = "Unreleased database connections."

    # Evidence receives no historical memory.
    assert root_cause not in evidence_prompt
    assert resolution not in evidence_prompt

    # Diagnosis receives historical causes, not resolutions.
    assert root_cause in diagnosis_prompt
    assert resolution not in diagnosis_prompt

    # Remediation receives permitted historical resolutions.
    assert resolution in remediation_prompt
    assert "historical_resolution" in remediation_prompt
    assert "M1" in remediation_prompt

    # Internal verification metadata remains excluded.
    assert "test_reviewer" not in remediation_prompt
    assert "Connection release metrics confirmed." not in (
        remediation_prompt
    )

    assert requests[2]["model"] == "qwen2.5:3b"

    assert all(
        suggestion.requires_human_approval
        for suggestion in result["remediation"].suggestions
    )


def test_remediation_memory_routed_request_isolation(
    monkeypatch,
    incident,
    evidence,
    diagnosis,
    remediation,
    runtime_working_memory,
):
    supervisor = make_gateway_supervisor()

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": output.model_dump_json(),
            }
            for output in (
                evidence,
                diagnosis,
                remediation,
                evidence,
                diagnosis,
                remediation,
            )
        ],
    )

    first = supervisor.run(
        incident,
        working_memory=runtime_working_memory,
    )

    second = supervisor.run(
        incident,
        working_memory=initialize_working_memory(),
    )

    assert first["status"] == "completed"
    assert second["status"] == "completed"

    assert len(first["historical_memories"]) == 1
    assert second["historical_memories"] == []

    assert len(requests) == 6

    resolution = "Correct connection lifecycle management."

    assert resolution in requests[2]["prompt"]
    assert resolution not in requests[5]["prompt"]

    assert supervisor.client.admission_guard is None


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_remediation_security_deterministic_empty_evidence(
    monkeypatch,
    incident,
    evidence,
    mode,
):
    snapshots = []

    def provider():
        snapshot = make_gateway_snapshot()
        snapshots.append(snapshot)
        return snapshot

    supervisor = make_gateway_supervisor(
        mode=mode,
        provider=provider,
    )

    empty = evidence.model_copy(
        update={"observations": []},
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": empty.model_dump_json(),
            },
            {
                "done": True,
                "response": empty.model_dump_json(),
            },
        ],
    )

    result = supervisor.run(incident)

    assert result["evidence"].observations == []
    assert result["remediation"].suggestions == []

    # Only evidence primary and recovery requests.
    assert len(requests) == 2
    assert len(snapshots) == 2


@pytest.mark.parametrize("mode", list(RoutingMode))
def test_routing_observability_success(
    monkeypatch,
    caplog,
    incident,
    evidence,
    diagnosis,
    remediation,
    mode,
):
    supervisor = make_gateway_supervisor(mode=mode)

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": output.model_dump_json(),
            }
            for output in (
                evidence,
                diagnosis,
                remediation,
            )
        ],
    )

    with caplog.at_level("INFO"):
        result = supervisor.run(incident)

    assert result["status"] == "completed"
    assert len(requests) == 3

    events = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Model routing |")
    ]

    assert len(events) == 6

    assert sum(
        "event=policy_selection" in event
        for event in events
    ) == 3

    assert sum(
        "event=runtime_admission" in event
        for event in events
    ) == 3

    for agent in ("evidence", "diagnosis", "remediation"):
        assert any(
            f"agent={agent} |" in event
            for event in events
        )

    for event in events:
        assert f"mode={mode.value}" in event
        assert "status=selected" in event
        assert "reason=" in event
        assert "duration_ms=" in event

    expected_diagnosis = (
        "qwen2.5:1.5b"
        if mode is RoutingMode.EXPERIMENTAL
        else "qwen2.5:3b"
    )

    assert any(
        "agent=diagnosis |" in event
        and f"model={expected_diagnosis}" in event
        for event in events
    )


def test_routing_observability_resource_rejection(
    monkeypatch,
    caplog,
    incident,
):
    supervisor = make_gateway_supervisor(
        provider=lambda: make_gateway_snapshot(
            memory_percent=10,
        ),
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    with caplog.at_level("INFO"):
        result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert result["failed_agent"] == "evidence_agent"
    assert requests == []

    events = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Model routing |")
    ]

    assert len(events) == 2

    assert "event=policy_selection" in events[0]
    assert "status=selected" in events[0]

    assert "event=runtime_admission" in events[1]
    assert "status=rejected" in events[1]
    assert "reason=resource_constraint" in events[1]


def test_routing_observability_discovery_failure(
    monkeypatch,
    caplog,
    incident,
):
    secret = "PRIVATE_RUNTIME_SECRET_XYZ987"

    def provider():
        raise RuntimeDiscoveryError(secret)

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    with caplog.at_level("INFO"):
        result = supervisor.run(incident)

    assert result["status"] == "failed"
    assert requests == []

    assert (
        "reason=runtime_discovery_unavailable"
        in caplog.text
    )

    assert secret not in caplog.text
    assert secret not in result["error"]


def test_routing_observability_excludes_sensitive_context(
    monkeypatch,
    caplog,
    incident,
    evidence,
    diagnosis,
    remediation,
    runtime_working_memory,
):
    secret = "PRIVATE_INCIDENT_CONTEXT_XYZ987"

    incident = incident.model_copy(
        update={
            "incident_description": (
                incident.incident_description
                + " "
                + secret
            ),
        },
    )

    supervisor = make_gateway_supervisor()

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": output.model_dump_json(),
            }
            for output in (
                evidence,
                diagnosis,
                remediation,
            )
        ],
    )

    with caplog.at_level("INFO"):
        result = supervisor.run(
            incident,
            working_memory=runtime_working_memory,
        )

    assert result["status"] == "completed"
    assert len(requests) == 3

    assert secret in requests[0]["prompt"]

    assert "Model routing |" in caplog.text

    for sensitive in (
        secret,
        "Unreleased database connections.",
        "Correct connection lifecycle management.",
        "test_reviewer",
        "Connection release metrics confirmed.",
    ):
        assert sensitive not in caplog.text


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "qwen2.5:1.5b"),
        ("num_ctx", 4096),
        ("num_predict", 256),
        ("base_url", "http://example.com"),
    ],
)
def test_routing_observability_rejects_discovery_mutation(
    monkeypatch,
    caplog,
    field,
    value,
):
    client = None

    def provider():
        setattr(client, field, value)
        return make_gateway_snapshot()

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    with caplog.at_level("INFO"):
        with pytest.raises(
            LLMAdmissionError,
            match="configuration changed",
        ):
            client.generate_structured(
                "Configuration mutation test.",
                GatewayTransportResponse,
            )

    assert requests == []

    assert "status=rejected" in caplog.text
    assert "reason=configuration_changed" in caplog.text


def test_routing_observability_rejects_router_replacement(
    monkeypatch,
    caplog,
):
    supervisor = None

    def provider():
        supervisor.model_router = None
        return make_gateway_snapshot()

    supervisor = make_gateway_supervisor(
        provider=provider,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    with caplog.at_level("INFO"):
        with pytest.raises(
            LLMAdmissionError,
            match="configuration changed",
        ):
            client.generate_structured(
                "Router replacement test.",
                GatewayTransportResponse,
            )

    assert requests == []
    assert "reason=configuration_changed" in caplog.text


def test_routing_observability_records_each_retry(
    monkeypatch,
    caplog,
):
    supervisor = make_gateway_supervisor()

    client = supervisor.build_guarded_model_client(
        AgentType.EVIDENCE,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [
            {
                "done": True,
                "response": "invalid JSON",
            },
            {
                "done": True,
                "response": '{"answer":"validated"}',
            },
        ],
    )

    with caplog.at_level("INFO"):
        result = client.generate_structured(
            "Retry observability test.",
            GatewayTransportResponse,
        )

    assert result.answer == "validated"
    assert len(requests) == 2

    events = [
        record.getMessage()
        for record in caplog.records
        if "event=runtime_admission"
        in record.getMessage()
    ]

    assert len(events) == 2

    assert all(
        "status=selected" in event
        for event in events
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "qwen2.5:1.5b"),
        ("num_ctx", 4096),
        ("num_predict", 256),
        ("base_url", "http://example.com"),
    ],
)
def test_routing_observability_transport_configuration(
    monkeypatch,
    caplog,
    field,
    value,
):
    client = None

    def guard(prompt):
        setattr(client, field, value)

    client = OllamaClient(
        model="qwen2.5:3b",
        num_ctx=8192,
        num_predict=768,
        admission_guard=guard,
    )

    requests = mock_gateway_transport(
        monkeypatch,
        [],
    )

    with caplog.at_level("INFO"):
        with pytest.raises(
            LLMAdmissionError,
            match="Guarded request configuration changed",
        ):
            client.generate_structured(
                "Transport configuration test.",
                GatewayTransportResponse,
            )

    assert requests == []

    assert (
        "reason=request_configuration_changed"
        in caplog.text
    )
# ============================================================
# Structured supervisor admission metadata
# ============================================================

@pytest.mark.parametrize(
    "memory_percent, expected_failure",
    [
        (65, "incompatible_resident_model"),
        (24, "insufficient_free_memory"),
        (None, "memory_information_unavailable"),
    ],
)
def test_admission_metadata_supervisor_resource_rejection(
    memory_percent,
    expected_failure,
):
    from src.model_router import (
        LoadedModel,
        get_model_capability,
    )
    from src.llm_client import LLMAdmissionError

    capability = get_model_capability("qwen2.5:3b")
    size = capability.storage_mb * 1_000_000

    resident = LoadedModel(
        model="qwen2.5:3b",
        digest=capability.expected_digest,
        size_bytes=size,
        size_vram_bytes=size,
        context_length=8192,
    )

    def provider():
        return make_gateway_snapshot(
            memory_percent=memory_percent,
            loaded_models=(resident,),
        )

    supervisor = make_gateway_supervisor(
        mode=RoutingMode.EXPERIMENTAL,
        provider=provider,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS,
    )

    with pytest.raises(LLMAdmissionError) as captured:
        client.admission_guard(
            "Investigate database connection timeout."
        )

    assert captured.value.reason == "resource_constraint"
    assert captured.value.resource_failure == expected_failure


def test_admission_metadata_supervisor_discovery_failure():
    from src.model_router import RuntimeDiscoveryError
    from src.llm_client import LLMAdmissionError

    def provider():
        raise RuntimeDiscoveryError(
            "Synthetic discovery failure."
        )

    supervisor = make_gateway_supervisor(
        mode=RoutingMode.EXPERIMENTAL,
        provider=provider,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS,
    )

    with pytest.raises(LLMAdmissionError) as captured:
        client.admission_guard(
            "Investigate database connection timeout."
        )

    assert (
        captured.value.reason
        == "runtime_discovery_unavailable"
    )
    assert captured.value.resource_failure is None

    assert "Synthetic discovery failure" not in str(
        captured.value
    )


def test_admission_metadata_supervisor_configuration_change():
    from src.llm_client import LLMAdmissionError

    supervisor = make_gateway_supervisor(
        mode=RoutingMode.EXPERIMENTAL,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS,
    )

    client.model = "qwen2.5:3b"

    with pytest.raises(LLMAdmissionError) as captured:
        client.admission_guard(
            "Investigate database connection timeout."
        )

    assert captured.value.reason == "configuration_changed"
    assert captured.value.resource_failure is None


def test_admission_metadata_supervisor_model_unavailable():
    from src.llm_client import LLMAdmissionError

    def provider():
        return make_gateway_snapshot(
            installed_models=(),
        )

    supervisor = make_gateway_supervisor(
        mode=RoutingMode.EXPERIMENTAL,
        provider=provider,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS,
    )

    with pytest.raises(LLMAdmissionError) as captured:
        client.admission_guard(
            "Investigate database connection timeout."
        )

    assert captured.value.reason == "model_unavailable"
    assert captured.value.resource_failure is None

# Supervisor fallback policy configuration tests

from src.model_router import FallbackPolicy


def make_policy_test_supervisor(
    *,
    mode=None,
    fallback_policy=None,
):
    from src.llm_client import OllamaClient
    from src.model_router import RoutingPolicy

    arguments = {
        "client": OllamaClient(),
        "fallback_policy": fallback_policy,
    }

    if mode is not None:
        arguments["routing_policy"] = RoutingPolicy(mode=mode)
        arguments["runtime_snapshot_provider"] = (
            make_gateway_snapshot
        )

    return MultiAgentSupervisor(**arguments)


def test_supervisor_fallback_policy_default():
    supervisor = make_policy_test_supervisor()

    assert supervisor.fallback_policy.enabled is False
    assert supervisor.fallback_policy.max_fallback_attempts == 1
    assert supervisor.fallback_policy.production_approved is False


@pytest.mark.parametrize(
    "mode",
    [RoutingMode.STATIC, RoutingMode.EXPERIMENTAL],
)
def test_supervisor_fallback_policy_routed_default(mode):
    supervisor = make_policy_test_supervisor(mode=mode)
    assert supervisor.fallback_policy.enabled is False


def test_supervisor_fallback_policy_experimental_enabled():
    policy = FallbackPolicy(enabled=True)

    supervisor = make_policy_test_supervisor(
        mode=RoutingMode.EXPERIMENTAL,
        fallback_policy=policy,
    )

    assert supervisor.fallback_policy is policy
    assert supervisor.fallback_policy.enabled is True


@pytest.mark.parametrize(
    "mode",
    [None, RoutingMode.STATIC],
)
def test_supervisor_fallback_policy_incompatible_mode(mode):
    with pytest.raises(
        ValueError,
        match="requires experimental routing",
    ):
        make_policy_test_supervisor(
            mode=mode,
            fallback_policy=FallbackPolicy(enabled=True),
        )


@pytest.mark.parametrize(
    "mode",
    [None, RoutingMode.STATIC, RoutingMode.EXPERIMENTAL],
)
def test_supervisor_fallback_policy_explicit_disabled(mode):
    policy = FallbackPolicy(enabled=False)

    supervisor = make_policy_test_supervisor(
        mode=mode,
        fallback_policy=policy,
    )

    assert supervisor.fallback_policy is policy
    assert supervisor.fallback_policy.enabled is False


@pytest.mark.parametrize(
    "policy",
    [True, False, {}, "enabled", 1],
)
def test_supervisor_fallback_policy_invalid_type(policy):
    with pytest.raises(TypeError):
        make_policy_test_supervisor(
            fallback_policy=policy,
        )


def test_supervisor_fallback_policy_read_only():
    supervisor = make_policy_test_supervisor()

    with pytest.raises(AttributeError):
        supervisor.fallback_policy = FallbackPolicy(
            enabled=True
        )


def test_supervisor_fallback_policy_instance_isolation():
    first = make_policy_test_supervisor(
        mode=RoutingMode.EXPERIMENTAL,
        fallback_policy=FallbackPolicy(enabled=True),
    )

    second = make_policy_test_supervisor(
        mode=RoutingMode.EXPERIMENTAL,
    )

    assert first.fallback_policy.enabled is True
    assert second.fallback_policy.enabled is False


def test_supervisor_fallback_policy_no_inference(monkeypatch):
    import urllib.request
    from src.llm_client import OllamaClient

    def prohibited(*args, **kwargs):
        pytest.fail("Policy configuration attempted inference.")

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        prohibited,
    )

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        prohibited,
    )

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        prohibited,
    )

    supervisor = make_policy_test_supervisor(
        mode=RoutingMode.EXPERIMENTAL,
        fallback_policy=FallbackPolicy(enabled=True),
    )

    assert supervisor.fallback_policy.enabled is True

# Supervisor primary admission provenance binding tests

from src.model_router import PrimaryFailureProvenance


def make_provenance_test_supervisor(
    *,
    enabled=True,
    provider=make_gateway_snapshot,
):
    from src.llm_client import OllamaClient
    from src.model_router import RoutingPolicy

    return MultiAgentSupervisor(
        client=OllamaClient(),
        routing_policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL
        ),
        runtime_snapshot_provider=provider,
        fallback_policy=FallbackPolicy(enabled=enabled),
    )


def test_supervisor_primary_provenance_binding():
    supervisor = make_provenance_test_supervisor()

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS
    )

    tracker = supervisor.get_primary_failure_provenance(
        client
    )

    assert type(tracker) is PrimaryFailureProvenance
    assert client.admission_guard == tracker.admission_guard
    assert client.model == "qwen2.5:1.5b"


def test_supervisor_primary_provenance_disabled():
    supervisor = make_provenance_test_supervisor(
        enabled=False
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS
    )

    assert supervisor.get_primary_failure_provenance(
        client
    ) is None

    assert not isinstance(
        getattr(client.admission_guard, "__self__", None),
        PrimaryFailureProvenance,
    )


@pytest.mark.parametrize(
    "agent",
    [AgentType.EVIDENCE, AgentType.REMEDIATION],
)
def test_supervisor_primary_provenance_other_agents(agent):
    supervisor = make_provenance_test_supervisor()

    client = supervisor.build_guarded_model_client(agent)

    assert supervisor.get_primary_failure_provenance(
        client
    ) is None

    assert not isinstance(
        getattr(client.admission_guard, "__self__", None),
        PrimaryFailureProvenance,
    )


def test_supervisor_primary_provenance_client_isolation():
    supervisor = make_provenance_test_supervisor()

    first = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS
    )

    second = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS
    )

    first_tracker = supervisor.get_primary_failure_provenance(
        first
    )

    second_tracker = supervisor.get_primary_failure_provenance(
        second
    )

    assert first_tracker is not None
    assert second_tracker is not None
    assert first_tracker is not second_tracker


def test_supervisor_primary_provenance_genuine_failure():
    from src.model_router import LoadedModel, get_model_capability
    from src.llm_client import LLMAdmissionError

    capability = get_model_capability("qwen2.5:3b")

    resident = LoadedModel(
        model="qwen2.5:3b",
        digest=capability.expected_digest,
        size_bytes=capability.storage_mb * 1000000,
        size_vram_bytes=capability.storage_mb * 1000000,
        context_length=8192,
    )

    supervisor = make_provenance_test_supervisor(
        provider=lambda: make_gateway_snapshot(
            loaded_models=(resident,),
        ),
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS
    )

    tracker = supervisor.get_primary_failure_provenance(
        client
    )

    prompt = "Investigate database timeout."

    with pytest.raises(LLMAdmissionError) as caught:
        client.admission_guard(prompt)

    assert caught.value.reason == "resource_constraint"
    assert caught.value.resource_failure == (
        "incompatible_resident_model"
    )

    assert tracker.consume(caught.value, prompt) is True
    assert tracker.consume(caught.value, prompt) is False


def test_supervisor_primary_provenance_nonrecoverable():
    from src.llm_client import LLMAdmissionError

    supervisor = make_provenance_test_supervisor(
        provider=lambda: make_gateway_snapshot(
            memory_percent=24
        ),
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS
    )

    tracker = supervisor.get_primary_failure_provenance(
        client
    )

    prompt = "Investigate database timeout."

    with pytest.raises(LLMAdmissionError) as caught:
        client.admission_guard(prompt)

    assert caught.value.resource_failure == (
        "insufficient_free_memory"
    )

    assert tracker.consume(caught.value, prompt) is False


def test_supervisor_primary_provenance_unguarded_client():
    from src.llm_client import OllamaClient

    supervisor = make_provenance_test_supervisor()

    client = OllamaClient(model="qwen2.5:1.5b")

    assert supervisor.get_primary_failure_provenance(
        client
    ) is None


def test_supervisor_primary_provenance_nonlocal_client():
    supervisor = make_provenance_test_supervisor()

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS
    )

    client.base_url = "http://example.com"

    assert supervisor.get_primary_failure_provenance(
        client
    ) is None


def test_supervisor_primary_provenance_model_mutation():
    supervisor = make_provenance_test_supervisor()

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS
    )

    client.model = "qwen2.5:3b"

    assert supervisor.get_primary_failure_provenance(
        client
    ) is None


def test_supervisor_primary_provenance_no_inference(monkeypatch):
    import urllib.request
    from src.llm_client import OllamaClient

    def prohibited(*args, **kwargs):
        pytest.fail("Provenance binding attempted inference.")

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        prohibited,
    )

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        prohibited,
    )

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        prohibited,
    )

    supervisor = make_provenance_test_supervisor()

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS
    )

    assert supervisor.get_primary_failure_provenance(
        client
    ) is not None

# Diagnosis structured recovery integration tests

from pydantic import BaseModel as DiagnosisRecoveryBaseModel


class DiagnosisRecoveryTestResponse(DiagnosisRecoveryBaseModel):
    answer: str


def make_diagnosis_recovery_test_context(
    *,
    enabled=True,
    provider=make_gateway_snapshot,
):
    from src.model_router import FallbackAttemptController

    supervisor = make_provenance_test_supervisor(
        enabled=enabled,
        provider=provider,
    )

    client = supervisor.build_guarded_model_client(
        AgentType.DIAGNOSIS
    )

    controller = FallbackAttemptController(
        supervisor.fallback_policy
    )

    return supervisor, client, controller


def make_diagnosis_recovery_resident_snapshot():
    from src.model_router import (
        LoadedModel,
        get_model_capability,
    )

    capability = get_model_capability("qwen2.5:3b")

    resident = LoadedModel(
        model="qwen2.5:3b",
        digest=capability.expected_digest,
        size_bytes=capability.storage_mb * 1000000,
        size_vram_bytes=capability.storage_mb * 1000000,
        context_length=8192,
    )

    return make_gateway_snapshot(
        loaded_models=(resident,),
    )


def mock_diagnosis_recovery_transport(
    monkeypatch,
    *,
    error=None,
    answer="Validated diagnosis.",
):
    import io
    import json
    import urllib.request

    requests = []

    class MockOpener:
        def open(self, request, timeout=None):
            requests.append(json.loads(request.data))

            if error is not None:
                raise error

            return io.BytesIO(
                json.dumps({
                    "done": True,
                    "done_reason": "stop",
                    "response": json.dumps({
                        "answer": answer
                    }),
                }).encode("utf-8")
            )

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *args: MockOpener(),
    )

    def prohibited(*args, **kwargs):
        pytest.fail("Unguarded inference attempted.")

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        prohibited,
    )

    return requests


def run_diagnosis_recovery_test(
    supervisor,
    client,
    controller,
    *,
    deadline=True,
):
    import time
    from src.execution_budget import execution_deadline

    token = execution_deadline.set(
        time.monotonic() + 60 if deadline else None
    )

    try:
        return supervisor.execute_diagnosis_with_recovery(
            client,
            controller,
            "Investigate database timeout.",
            DiagnosisRecoveryTestResponse,
        )
    finally:
        execution_deadline.reset(token)


def test_diagnosis_recovery_integration_success(monkeypatch):
    supervisor, client, controller = (
        make_diagnosis_recovery_test_context(
            provider=make_diagnosis_recovery_resident_snapshot,
        )
    )

    requests = mock_diagnosis_recovery_transport(monkeypatch)

    result = run_diagnosis_recovery_test(
        supervisor, client, controller
    )

    assert result.answer == "Validated diagnosis."
    assert len(requests) == 1
    assert requests[0]["model"] == "qwen2.5:3b"
    assert controller.attempts_used == 1
    assert controller.status.value == "succeeded"


def test_diagnosis_recovery_integration_primary_success(
    monkeypatch,
):
    supervisor, client, controller = (
        make_diagnosis_recovery_test_context()
    )

    requests = mock_diagnosis_recovery_transport(monkeypatch)

    result = run_diagnosis_recovery_test(
        supervisor, client, controller
    )

    assert result.answer == "Validated diagnosis."
    assert len(requests) == 1
    assert requests[0]["model"] == "qwen2.5:1.5b"
    assert controller.attempts_used == 0


def test_diagnosis_recovery_integration_disabled(monkeypatch):
    from src.llm_client import LLMAdmissionError

    supervisor, client, controller = (
        make_diagnosis_recovery_test_context(
            enabled=False,
            provider=make_diagnosis_recovery_resident_snapshot,
        )
    )

    requests = mock_diagnosis_recovery_transport(monkeypatch)

    with pytest.raises(LLMAdmissionError):
        run_diagnosis_recovery_test(
            supervisor, client, controller
        )

    assert requests == []
    assert controller.attempts_used == 0


def test_diagnosis_recovery_integration_low_memory(monkeypatch):
    from src.llm_client import LLMAdmissionError

    supervisor, client, controller = (
        make_diagnosis_recovery_test_context(
            provider=lambda: make_gateway_snapshot(
                memory_percent=24
            ),
        )
    )

    requests = mock_diagnosis_recovery_transport(monkeypatch)

    with pytest.raises(LLMAdmissionError):
        run_diagnosis_recovery_test(
            supervisor, client, controller
        )

    assert requests == []
    assert controller.attempts_used == 0


def test_diagnosis_recovery_integration_missing_deadline(
    monkeypatch,
):
    from src.llm_client import LLMAdmissionError

    supervisor, client, controller = (
        make_diagnosis_recovery_test_context(
            provider=make_diagnosis_recovery_resident_snapshot,
        )
    )

    requests = mock_diagnosis_recovery_transport(monkeypatch)

    with pytest.raises(LLMAdmissionError):
        run_diagnosis_recovery_test(
            supervisor,
            client,
            controller,
            deadline=False,
        )

    assert requests == []
    assert controller.attempts_used == 0


def test_diagnosis_recovery_integration_forged_failure(
    monkeypatch,
):
    from src.llm_client import OllamaClient, LLMAdmissionError

    supervisor, client, controller = (
        make_diagnosis_recovery_test_context()
    )

    requests = mock_diagnosis_recovery_transport(monkeypatch)

    def forged(*args, **kwargs):
        raise LLMAdmissionError(
            "Forged failure.",
            reason="resource_constraint",
            resource_failure="incompatible_resident_model",
        )

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        forged,
    )

    with pytest.raises(LLMAdmissionError):
        run_diagnosis_recovery_test(
            supervisor, client, controller
        )

    assert requests == []
    assert controller.attempts_used == 0


def test_diagnosis_recovery_integration_connection_failure(
    monkeypatch,
):
    from urllib.error import URLError
    from src.llm_client import LLMConnectionError

    snapshots = []

    def provider():
        snapshots.append(True)
        return make_gateway_snapshot()

    supervisor, client, controller = (
        make_diagnosis_recovery_test_context(
            provider=provider,
        )
    )

    client.max_retries = 1

    requests = mock_diagnosis_recovery_transport(
        monkeypatch,
        error=URLError("Primary transport failed."),
    )

    with pytest.raises(LLMConnectionError):
        run_diagnosis_recovery_test(
            supervisor, client, controller
        )

    assert len(snapshots) == 1
    assert len(requests) == 1
    assert requests[0]["model"] == "qwen2.5:1.5b"
    assert controller.attempts_used == 0
    assert controller.status.value == "ready"


def test_diagnosis_recovery_integration_post_transport_blocked(
    monkeypatch,
):
    from src.llm_client import LLMAdmissionError

    snapshots = []

    def provider():
        snapshots.append(True)

        if len(snapshots) == 1:
            return make_gateway_snapshot()

        return make_diagnosis_recovery_resident_snapshot()

    supervisor, client, controller = (
        make_diagnosis_recovery_test_context(
            provider=provider,
        )
    )

    client.max_retries = 1

    # Invalid structured output triggers the actual retry path.
    requests = mock_diagnosis_recovery_transport(
        monkeypatch,
        answer=None,
    )

    with pytest.raises(LLMAdmissionError) as caught:
        run_diagnosis_recovery_test(
            supervisor, client, controller
        )

    assert caught.value.resource_failure == (
        "incompatible_resident_model"
    )

    assert len(snapshots) == 2
    assert len(requests) == 1
    assert requests[0]["model"] == "qwen2.5:1.5b"
    assert controller.attempts_used == 0
    assert controller.status.value == "ready"


def test_diagnosis_recovery_integration_fallback_failure(
    monkeypatch,
):
    from urllib.error import URLError
    from src.llm_client import LLMConnectionError

    supervisor, client, controller = (
        make_diagnosis_recovery_test_context(
            provider=make_diagnosis_recovery_resident_snapshot,
        )
    )

    requests = mock_diagnosis_recovery_transport(
        monkeypatch,
        error=URLError("Fallback transport failed."),
    )

    with pytest.raises(LLMConnectionError):
        run_diagnosis_recovery_test(
            supervisor, client, controller
        )

    assert len(requests) == 1
    assert requests[0]["model"] == "qwen2.5:3b"
    assert controller.attempts_used == 1
    assert controller.status.value == "failed"


def test_diagnosis_recovery_integration_metadata_preserved(
    monkeypatch,
):
    from src.llm_client import OllamaClient

    supervisor, client, controller = (
        make_diagnosis_recovery_test_context()
    )

    captured = {}

    def generate(
        self,
        prompt,
        response_schema,
        agent_name="unknown",
        request_id=None,
    ):
        captured.update({
            "agent_name": agent_name,
            "request_id": request_id,
        })

        return response_schema(answer="Validated diagnosis.")

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        generate,
    )

    result = supervisor.execute_diagnosis_with_recovery(
        client,
        controller,
        "Investigate database timeout.",
        DiagnosisRecoveryTestResponse,
        agent_name="diagnosis",
        request_id="test-request-001",
    )

    assert result.answer == "Validated diagnosis."
    assert captured == {
        "agent_name": "diagnosis",
        "request_id": "test-request-001",
    }
    assert controller.attempts_used == 0

# Investigation-scoped fallback ownership tests

from src.agents.supervisor import (
    _with_investigation_fallback,
    _investigation_fallback_controller,
)


def test_investigation_fallback_scope_default():
    supervisor = make_provenance_test_supervisor()

    assert (
        supervisor.get_investigation_fallback_controller()
        is None
    )


def test_investigation_fallback_scope_enabled():
    supervisor = make_provenance_test_supervisor()

    @_with_investigation_fallback
    def investigation(self):
        controller = (
            self.get_investigation_fallback_controller()
        )

        assert controller is not None
        assert controller.attempts_used == 0
        assert controller.status.value == "ready"

        return controller

    controller = investigation(supervisor)

    assert controller is not None

    assert (
        supervisor.get_investigation_fallback_controller()
        is None
    )


def test_investigation_fallback_scope_disabled():
    supervisor = make_provenance_test_supervisor(
        enabled=False
    )

    @_with_investigation_fallback
    def investigation(self):
        return self.get_investigation_fallback_controller()

    assert investigation(supervisor) is None


def test_investigation_fallback_scope_sequential_isolation():
    supervisor = make_provenance_test_supervisor()

    @_with_investigation_fallback
    def investigation(self):
        return self.get_investigation_fallback_controller()

    first = investigation(supervisor)
    second = investigation(supervisor)

    assert first is not None
    assert second is not None
    assert first is not second


def test_investigation_fallback_scope_owner_isolation():
    first = make_provenance_test_supervisor()
    second = make_provenance_test_supervisor()

    @_with_investigation_fallback
    def investigation(self):
        assert (
            self.get_investigation_fallback_controller()
            is not None
        )

        assert (
            second.get_investigation_fallback_controller()
            is None
        )

    investigation(first)


def test_investigation_fallback_scope_exception_cleanup():
    supervisor = make_provenance_test_supervisor()

    @_with_investigation_fallback
    def investigation(self):
        assert (
            self.get_investigation_fallback_controller()
            is not None
        )

        raise RuntimeError("Investigation failed.")

    with pytest.raises(RuntimeError):
        investigation(supervisor)

    assert (
        supervisor.get_investigation_fallback_controller()
        is None
    )


def test_investigation_fallback_scope_nested_restoration():
    supervisor = make_provenance_test_supervisor()

    @_with_investigation_fallback
    def inner(self):
        return self.get_investigation_fallback_controller()

    @_with_investigation_fallback
    def outer(self):
        before = (
            self.get_investigation_fallback_controller()
        )

        nested = inner(self)

        after = (
            self.get_investigation_fallback_controller()
        )

        assert before is after
        assert nested is not before

    outer(supervisor)

    assert (
        supervisor.get_investigation_fallback_controller()
        is None
    )


def test_investigation_fallback_scope_concurrent_isolation():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    supervisor = make_provenance_test_supervisor()
    barrier = Barrier(4)

    @_with_investigation_fallback
    def investigation(self):
        before = (
            self.get_investigation_fallback_controller()
        )

        barrier.wait(timeout=10)

        after = (
            self.get_investigation_fallback_controller()
        )

        assert before is after
        return before

    with ThreadPoolExecutor(max_workers=4) as executor:
        controllers = list(
            executor.map(
                lambda _: investigation(supervisor),
                range(4),
            )
        )

    assert all(
        controller is not None
        for controller in controllers
    )

    assert len({
        id(controller)
        for controller in controllers
    }) == 4


def test_investigation_fallback_scope_run_decorated():
    supervisor = make_provenance_test_supervisor()

    assert hasattr(supervisor.run, "__wrapped__")


def test_investigation_fallback_scope_generator_available():
    import inspect
    from src.agents.diagnosis_agent import DiagnosisAgent

    signature = inspect.signature(DiagnosisAgent.run)

    assert "structured_generator" in signature.parameters

    assert (
        signature.parameters["structured_generator"].default
        is None
    )

# End-to-end supervisor fallback validation

def mock_graph_fallback_transport(
    monkeypatch,
    *,
    invalid_diagnosis=False,
    fail_diagnosis=False,
):
    import io
    import json
    import urllib.request
    from copy import deepcopy
    from urllib.error import URLError

    requests = []

    responses = deepcopy({'diagnosis': {'diagnostic_checks': [{'check': 'Inspect connection '
                                               'release metrics.',
                                      'purpose': 'Identify possible '
                                                 'connection leaks.',
                                      'supporting_evidence_ids': ['E1']}],
               'hypotheses': [{'hypothesis': 'Possible connection pool '
                                             'exhaustion.',
                               'hypothesis_id': 'H1',
                               'supporting_evidence_ids': ['E1', 'E2'],
                               'verification_required': 'Confirm '
                                                        'whether '
                                                        'connections '
                                                        'are '
                                                        'unreleased.'}]},
 'evidence': {'evidence_gaps': ['Connection release metrics '
                                'unavailable.'],
              'observations': [{'evidence_id': 'E1',
                                'observation': 'Connection pool '
                                               'reached capacity.',
                                'source_excerpt': 'Connection pool '
                                                  'reached capacity.'},
                               {'evidence_id': 'E2',
                                'observation': 'Connection requests '
                                               'timed out.',
                                'source_excerpt': 'Connection requests '
                                                  'timed out.'}],
              'suspicious_instruction_detected': False},
 'remediation': {'suggestions': [{'recommendation': 'Correct '
                                                    'connection '
                                                    'lifecycle '
                                                    'management.',
                                  'related_hypothesis_id': 'H1',
                                  'required_condition': 'Confirm that '
                                                        'connection '
                                                        'leaks are '
                                                        'causing pool '
                                                        'exhaustion.',
                                  'requires_human_approval': True,
                                  'supporting_evidence_ids': ['E1',
                                                              'E2']}]}})

    if invalid_diagnosis:
        hypotheses = responses["diagnosis"]["hypotheses"]

        assert hypotheses

        hypothesis = hypotheses[0]

        reference_keys = [
            key for key, value in hypothesis.items()
            if "evidence" in key
            and isinstance(value, list)
        ]

        assert reference_keys

        hypothesis[reference_keys[0]] = ["E999"]

    class MockOpener:
        def open(self, request, timeout=None):
            payload = json.loads(request.data)

            properties = payload.get(
                "format", {}
            ).get("properties", {})

            if "observations" in properties:
                agent = "evidence"
            elif "hypotheses" in properties:
                agent = "diagnosis"
            elif "suggestions" in properties:
                agent = "remediation"
            else:
                pytest.fail("Unexpected response schema.")

            requests.append({
                "agent": agent,
                "model": payload["model"],
                "timeout": timeout,
            })

            if agent == "diagnosis" and fail_diagnosis:
                raise URLError("Mock fallback transport failure.")

            return io.BytesIO(
                json.dumps({
                    "done": True,
                    "done_reason": "stop",
                    "response": json.dumps(responses[agent]),
                }).encode("utf-8")
            )

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *args: MockOpener(),
    )

    def prohibited(*args, **kwargs):
        pytest.fail("Unexpected unguarded inference.")

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        prohibited,
    )

    return requests


def make_graph_fallback_e2e_supervisor(
    *,
    enabled=True,
    low_memory=False,
):
    snapshots = []

    def provider():
        snapshots.append(True)

        if low_memory and len(snapshots) > 1:
            return make_gateway_snapshot(memory_percent=24)

        return make_diagnosis_recovery_resident_snapshot()

    supervisor = make_provenance_test_supervisor(
        enabled=enabled,
        provider=provider,
    )

    return supervisor, snapshots


def run_graph_fallback_e2e(
    supervisor,
    incident,
    *,
    deadline=True,
):
    import time
    from src.execution_budget import execution_deadline

    previous = execution_deadline.get()

    token = execution_deadline.set(
        time.monotonic() + 60 if deadline else None
    )

    try:
        result = supervisor.run(incident)
    finally:
        execution_deadline.reset(token)

    assert execution_deadline.get() == previous

    assert (
        supervisor.get_investigation_fallback_controller()
        is None
    )

    return result


def assert_graph_fallback_diagnosis_failed(result):
    assert result["status"] == "failed"
    assert result["failed_agent"] == "diagnosis_agent"

    assert "remediation_agent" in result["skipped_agents"]

    assert result["evidence"].observations

    assert not result["remediation"].suggestions


def test_graph_fallback_e2e_success(
    monkeypatch,
    incident,
):
    supervisor, snapshots = (
        make_graph_fallback_e2e_supervisor()
    )

    requests = mock_graph_fallback_transport(monkeypatch)

    result = run_graph_fallback_e2e(
        supervisor, incident
    )

    assert result["status"] == "completed", result

    assert [
        (request["agent"], request["model"])
        for request in requests
    ] == [
        ("evidence", "qwen2.5:3b"),
        ("diagnosis", "qwen2.5:3b"),
        ("remediation", "qwen2.5:3b"),
    ]

    assert len(snapshots) >= 5

    assert result["evidence"].observations
    assert result["diagnosis"].hypotheses

    assert "remediation_agent" in result["executed_agents"]

    assert all(
        suggestion.requires_human_approval
        for suggestion in result["remediation"].suggestions
    )


def test_graph_fallback_e2e_disabled(
    monkeypatch,
    incident,
):
    supervisor, snapshots = (
        make_graph_fallback_e2e_supervisor(
            enabled=False,
        )
    )

    requests = mock_graph_fallback_transport(monkeypatch)

    result = run_graph_fallback_e2e(
        supervisor, incident
    )

    assert_graph_fallback_diagnosis_failed(result)

    assert [
        request["agent"]
        for request in requests
    ] == ["evidence"]


def test_graph_fallback_e2e_missing_deadline(
    monkeypatch,
    incident,
):
    supervisor, snapshots = (
        make_graph_fallback_e2e_supervisor()
    )

    requests = mock_graph_fallback_transport(monkeypatch)

    result = run_graph_fallback_e2e(
        supervisor,
        incident,
        deadline=False,
    )

    assert_graph_fallback_diagnosis_failed(result)

    assert [
        request["agent"]
        for request in requests
    ] == ["evidence"]

    assert len(snapshots) == 2


def test_graph_fallback_e2e_low_memory(
    monkeypatch,
    incident,
):
    supervisor, snapshots = (
        make_graph_fallback_e2e_supervisor(
            low_memory=True,
        )
    )

    requests = mock_graph_fallback_transport(monkeypatch)

    result = run_graph_fallback_e2e(
        supervisor, incident
    )

    assert_graph_fallback_diagnosis_failed(result)

    assert [
        request["agent"]
        for request in requests
    ] == ["evidence"]


def test_graph_fallback_e2e_transport_failure(
    monkeypatch,
    incident,
):
    supervisor, snapshots = (
        make_graph_fallback_e2e_supervisor()
    )

    requests = mock_graph_fallback_transport(
        monkeypatch,
        fail_diagnosis=True,
    )

    result = run_graph_fallback_e2e(
        supervisor, incident
    )

    assert_graph_fallback_diagnosis_failed(result)

    assert [
        (request["agent"], request["model"])
        for request in requests
    ] == [
        ("evidence", "qwen2.5:3b"),
        ("diagnosis", "qwen2.5:3b"),
    ]


def test_graph_fallback_e2e_invalid_diagnosis(
    monkeypatch,
    incident,
):
    supervisor, snapshots = (
        make_graph_fallback_e2e_supervisor()
    )

    requests = mock_graph_fallback_transport(
        monkeypatch,
        invalid_diagnosis=True,
    )

    result = run_graph_fallback_e2e(
        supervisor, incident
    )

    assert_graph_fallback_diagnosis_failed(result)

    diagnosis_requests = [
        request for request in requests
        if request["agent"] == "diagnosis"
    ]

    assert len(diagnosis_requests) == 1

    assert not any(
        request["agent"] == "remediation"
        for request in requests
    )


def test_graph_fallback_e2e_sequential_investigations(
    monkeypatch,
    incident,
):
    supervisor, snapshots = (
        make_graph_fallback_e2e_supervisor()
    )

    requests = mock_graph_fallback_transport(monkeypatch)

    first = run_graph_fallback_e2e(
        supervisor, incident
    )

    second = run_graph_fallback_e2e(
        supervisor, incident
    )

    assert first["status"] == "completed", first
    assert second["status"] == "completed", second

    diagnosis_requests = [
        request for request in requests
        if request["agent"] == "diagnosis"
    ]

    assert len(diagnosis_requests) == 2

    assert all(
        request["model"] == "qwen2.5:3b"
        for request in diagnosis_requests
    )
