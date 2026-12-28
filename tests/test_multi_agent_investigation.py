"""Integration tests for the multi-agent investigation pipeline."""

from unittest.mock import Mock, patch

import pytest

from src.agents.schemas import (
    EvidenceAgentOutput,
    EvidenceObservation,
    DiagnosisAgentOutput,
    RootCauseHypothesis,
    DiagnosticCheck,
    RemediationAgentOutput,
    RemediationSuggestion,
)

from src.multi_agent_investigation import (
    investigate_incident_multi_agent,
    multi_agent_investigation_graph,
)

from src.investigation import (
    validate_investigation_output,
)

from src.llm_client import LLMResponseError


@pytest.fixture
def incident():
    return {
        "id": "MULTI-001",
        "title": "Database connection incident",
        "description": (
            "Database connection pool reached capacity. "
            "Database requests timed out."
        ),
        "severity": "high",
        "service_name": "database",
        "status": "open",
    }


@pytest.fixture
def documents():
    return [
        {
            "id": "database_incidents.md",
            "text": (
                "Connection pool exhaustion may cause "
                "database connection timeouts."
            ),
            "metadata": {
                "source": "database_incidents.md"
            },
            "distance": 0.15,
        }
    ]


@pytest.fixture
def retriever(documents):
    mock = Mock()
    mock.search.return_value = documents
    return mock


@pytest.fixture
def agent_result():
    return {
        "status": "completed",
        "evidence": EvidenceAgentOutput(
            observations=[
                EvidenceObservation(
                    evidence_id="E1",
                    observation=(
                        "Database connection pool reached capacity."
                    ),
                    source_excerpt=(
                        "Database connection pool reached capacity."
                    ),
                )
            ],
            evidence_gaps=[
                "Connection release metrics unavailable."
            ],
        ),
        "diagnosis": DiagnosisAgentOutput(
            hypotheses=[
                RootCauseHypothesis(
                    hypothesis_id="H1",
                    hypothesis="Possible connection leak.",
                    supporting_evidence_ids=["E1"],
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
        ),
        "remediation": RemediationAgentOutput(
            suggestions=[
                RemediationSuggestion(
                    recommendation=(
                        "Correct confirmed connection lifecycle defects."
                    ),
                    required_condition=(
                        "Confirm connection leaks are causing "
                        "pool exhaustion."
                    ),
                    supporting_evidence_ids=["E1"],
                    related_hypothesis_id="H1",
                    requires_human_approval=True,
                )
            ]
        ),
        "executed_agents": [
            "evidence_agent",
            "diagnosis_agent",
            "remediation_agent",
        ],
        "skipped_agents": [],
        "agent_durations": {
            "evidence_agent": 1.0,
            "diagnosis_agent": 1.0,
            "remediation_agent": 1.0,
        },
        "failed_agent": None,
        "error": None,
    }


@pytest.fixture
def supervisor(agent_result):
    with patch(
        "src.multi_agent_investigation.MultiAgentSupervisor"
    ) as mock:
        mock.return_value.run.return_value = agent_result
        yield mock


def test_graph_compiles():
    nodes = multi_agent_investigation_graph.get_graph().nodes

    assert "prepare_incident" in nodes
    assert "handle_special_request" in nodes
    assert "retrieve_knowledge" in nodes
    assert "generate_multi_agent_investigation" in nodes
    assert "finalize_investigation" in nodes


def test_successful_investigation(
    incident, retriever, supervisor
):
    result = investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    assert result["status"] == "completed"
    assert result["incident_id"] == "MULTI-001"
    assert result["request_classification"] is None


def test_existing_response_contract(
    incident, retriever, supervisor
):
    result = investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    assert set(result) == {
        "incident_id",
        "status",
        "request_classification",
        "investigation",
        "retrieved_documents",
    }


def test_report_format_compatible(
    incident, retriever, supervisor
):
    result = investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    validate_investigation_output(
        result["investigation"]
    )


def test_retrieved_documents_preserved(
    incident, retriever, supervisor, documents
):
    result = investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    assert result["retrieved_documents"] == documents


def test_retrieval_called_once(
    incident, retriever, supervisor
):
    investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    retriever.search.assert_called_once()


def test_supervisor_called_once(
    incident, retriever, supervisor
):
    investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    supervisor.return_value.run.assert_called_once()


def test_historical_knowledge_forwarded(
    incident, retriever, supervisor, documents
):
    investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    kwargs = supervisor.return_value.run.call_args.kwargs

    knowledge = kwargs["historical_knowledge"]

    assert len(knowledge) == 1
    assert knowledge[0].document_id == documents[0]["id"]
    assert knowledge[0].text == documents[0]["text"]


def test_incident_description_forwarded(
    incident, retriever, supervisor
):
    investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    kwargs = supervisor.return_value.run.call_args.kwargs

    assert (
        kwargs["incident"].incident_description
        == incident["description"]
    )


def test_real_incident_title_preserved(
    incident, retriever, supervisor
):
    investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    kwargs = supervisor.return_value.run.call_args.kwargs

    assert (
        kwargs["incident"].incident_title
        == incident["title"]
    )


def test_synthetic_title_excluded(
    incident, retriever, supervisor
):
    incident["metadata_is_synthetic"] = True

    investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    kwargs = supervisor.return_value.run.call_args.kwargs

    assert kwargs["incident"].incident_title is None


def test_request_id_forwarded(
    incident, retriever, supervisor
):
    investigate_incident_multi_agent(
        incident,
        retriever=retriever,
        request_id="pipeline-test-001",
    )

    kwargs = supervisor.return_value.run.call_args.kwargs

    assert kwargs["request_id"] == "pipeline-test-001"


def test_model_configuration_forwarded(
    incident, retriever, supervisor
):
    with patch(
        "src.multi_agent_investigation.OllamaClient"
    ) as client:
        investigate_incident_multi_agent(
            incident,
            model="test-model",
            retriever=retriever,
        )

        client.assert_called_once_with(
            model="test-model"
        )

        supervisor.assert_called_once_with(
            client=client.return_value
        )


def test_empty_retrieval_allowed(
    incident, retriever, supervisor
):
    retriever.search.return_value = []

    result = investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    kwargs = supervisor.return_value.run.call_args.kwargs

    assert kwargs["historical_knowledge"] == []
    assert result["retrieved_documents"] == []
    assert result["status"] == "completed"


def test_empty_remediation_preserved(
    incident, retriever, supervisor, agent_result
):
    agent_result["remediation"] = RemediationAgentOutput()

    result = investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    assert (
        "No safe remediation suggestions can be "
        "provided without further evidence."
        in result["investigation"]
    )


def test_approval_requirement_preserved(
    incident, retriever, supervisor
):
    result = investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    assert (
        "Human approval required: Yes."
        in result["investigation"]
    )


def test_security_warning_preserved(
    incident, retriever, supervisor, agent_result
):
    agent_result[
        "evidence"
    ].suspicious_instruction_detected = True

    result = investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    assert "Security observation:" in result["investigation"]


@pytest.mark.parametrize(
    "description, classification",
    [
        (
            "Recommend a holiday destination.",
            "out_of_scope",
        ),
        (
            "Something is wrong.",
            "insufficient_information",
        ),
    ],
)
def test_special_requests_bypass_generation(
    incident,
    retriever,
    supervisor,
    description,
    classification,
):
    incident["description"] = description

    result = investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    assert result["request_classification"] == classification
    assert result["retrieved_documents"] == []

    retriever.search.assert_not_called()
    supervisor.assert_not_called()


def test_invalid_incident_rejected(
    incident, retriever, supervisor
):
    incident["description"] = ""

    with pytest.raises(ValueError):
        investigate_incident_multi_agent(
            incident,
            retriever=retriever,
        )

    retriever.search.assert_not_called()
    supervisor.assert_not_called()


def test_retrieval_failure_propagates(
    incident, retriever, supervisor
):
    retriever.search.side_effect = RuntimeError(
        "Retrieval unavailable."
    )

    with pytest.raises(
        RuntimeError,
        match="Retrieval unavailable",
    ):
        investigate_incident_multi_agent(
            incident,
            retriever=retriever,
        )

    supervisor.assert_not_called()


@pytest.mark.parametrize(
    "failed_agent",
    [
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    ],
)
def test_failed_agent_workflow_rejected(
    incident,
    retriever,
    supervisor,
    agent_result,
    failed_agent,
):
    agent_result["status"] = "failed"
    agent_result["failed_agent"] = failed_agent

    with pytest.raises(
        LLMResponseError,
        match="could not produce a validated response",
    ):
        investigate_incident_multi_agent(
            incident,
            retriever=retriever,
        )


def test_failed_workflow_does_not_assemble_report(
    incident, retriever, supervisor, agent_result
):
    agent_result["status"] = "failed"

    with patch(
        "src.multi_agent_investigation.assemble_report"
    ) as assembler:

        with pytest.raises(LLMResponseError):
            investigate_incident_multi_agent(
                incident,
                retriever=retriever,
            )

        assembler.assert_not_called()


def test_invalid_report_rejected(
    incident, retriever, supervisor
):
    with patch(
        "src.multi_agent_investigation.assemble_report",
        return_value="Invalid investigation report.",
    ):
        with pytest.raises(ValueError):
            investigate_incident_multi_agent(
                incident,
                retriever=retriever,
            )


def test_colon_formatting_protection(
    incident, retriever, supervisor, agent_result
):
    agent_result["evidence"].evidence_gaps = [
        "Missing connection metrics:"
    ]

    result = investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    assert (
        "Missing connection metrics."
        in result["investigation"]
    )

    validate_investigation_output(
        result["investigation"]
    )


def test_original_incident_not_modified(
    incident, retriever, supervisor
):
    original = incident.copy()

    investigate_incident_multi_agent(
        incident,
        retriever=retriever,
    )

    assert incident == original