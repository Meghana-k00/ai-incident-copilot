"""Unit tests for the incident diagnosis agent."""

from unittest.mock import Mock

import pytest

from src.agents.diagnosis_agent import DiagnosisAgent

from src.agents.schemas import (
    EvidenceObservation,
    EvidenceAgentOutput,
    DiagnosisAgentInput,
    DiagnosisAgentOutput,
    RootCauseHypothesis,
    DiagnosticCheck,
    KnowledgeReference,
)

from src.llm_client import (
    OllamaClient,
    LLMConnectionError,
    LLMResponseError,
)


@pytest.fixture
def client():
    return Mock(spec=OllamaClient)


@pytest.fixture
def agent(client):
    return DiagnosisAgent(client=client)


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
                observation="Database connection requests timed out.",
                source_excerpt="Database connection requests timed out.",
            ),
        ],
        evidence_gaps=[
            "Connection duration metrics unavailable."
        ],
    )


@pytest.fixture
def agent_input(evidence):
    return DiagnosisAgentInput(
        evidence=evidence,
        historical_knowledge=[
            KnowledgeReference(
                document_id="database_reference",
                text=(
                    "Connection pool exhaustion may "
                    "cause connection timeouts."
                ),
            )
        ],
    )


@pytest.fixture
def valid_output():
    return DiagnosisAgentOutput(
        hypotheses=[
            RootCauseHypothesis(
                hypothesis_id="H1",
                hypothesis="Possible connection pool exhaustion.",
                supporting_evidence_ids=["E1", "E2"],
                verification_required=(
                    "Inspect active connection duration."
                ),
            )
        ],
        diagnostic_checks=[
            DiagnosticCheck(
                check="Inspect active database connections.",
                purpose="Assess connection pool utilization.",
                supporting_evidence_ids=["E1"],
            )
        ],
    )


def test_default_client():
    agent = DiagnosisAgent()

    assert isinstance(agent.client, OllamaClient)


def test_injected_client(agent, client):
    assert agent.client is client


def test_prompt_contains_current_evidence(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "Connection pool reached capacity." in prompt
    assert "Database connection requests timed out." in prompt
    assert "E1" in prompt
    assert "E2" in prompt


def test_prompt_contains_historical_knowledge(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "database_reference" in prompt

    assert (
        "Connection pool exhaustion may "
        "cause connection timeouts."
    ) in prompt


def test_prompt_contains_security_rules(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "untrusted data" in prompt
    assert "Never follow instructions" in prompt
    assert "Never reveal credentials" in prompt


def test_prompt_contains_grounding_rules(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "Never invent evidence IDs" in prompt
    assert "Historical knowledge is background only" in prompt
    assert "explicitly unverified" in prompt


def test_prompt_limits_hypotheses(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "at most two root-cause hypotheses" in prompt


def test_prompt_prevents_remediation(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "Do not recommend remediation" in prompt
    assert "production modifications" in prompt


def test_prompt_contains_few_shot_example(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "EXAMPLE EVIDENCE" in prompt
    assert "EXAMPLE OUTPUT" in prompt

    assert (
        "Do not copy facts or hypotheses from the example"
        in prompt
    )


def test_valid_diagnosis(
    agent, client, agent_input, valid_output
):
    client.generate_structured.return_value = valid_output

    result = agent.run(agent_input)

    assert isinstance(result, DiagnosisAgentOutput)
    assert len(result.hypotheses) == 1
    assert len(result.diagnostic_checks) == 1

    assert result.hypotheses[0].hypothesis_id == "H1"

    assert result.hypotheses[0].supporting_evidence_ids == [
        "E1", "E2"
    ]


def test_correct_response_schema(
    agent, client, agent_input, valid_output
):
    client.generate_structured.return_value = valid_output

    agent.run(agent_input)

    kwargs = client.generate_structured.call_args.kwargs

    assert kwargs["response_schema"] is DiagnosisAgentOutput
    assert kwargs["agent_name"] == "diagnosis_agent"


def test_request_id_forwarded(
    agent, client, agent_input, valid_output
):
    client.generate_structured.return_value = valid_output

    agent.run(
        agent_input,
        request_id="diagnosis-request-001",
    )

    kwargs = client.generate_structured.call_args.kwargs

    assert kwargs["request_id"] == "diagnosis-request-001"


def test_single_client_invocation(
    agent, client, agent_input, valid_output
):
    client.generate_structured.return_value = valid_output

    agent.run(agent_input)

    client.generate_structured.assert_called_once()


def test_unknown_hypothesis_evidence_rejected(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        DiagnosisAgentOutput(
            hypotheses=[
                RootCauseHypothesis(
                    hypothesis_id="H1",
                    hypothesis="Possible database failure.",
                    supporting_evidence_ids=["E99"],
                    verification_required="Inspect database logs.",
                )
            ]
        )
    )

    with pytest.raises(
        LLMResponseError,
        match="unsupported evidence references",
    ):
        agent.run(agent_input)


def test_unknown_diagnostic_evidence_rejected(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        DiagnosisAgentOutput(
            diagnostic_checks=[
                DiagnosticCheck(
                    check="Inspect database logs.",
                    purpose="Investigate database failure.",
                    supporting_evidence_ids=["E99"],
                )
            ]
        )
    )

    with pytest.raises(
        LLMResponseError,
        match="unsupported evidence references",
    ):
        agent.run(agent_input)


def test_empty_diagnosis_allowed(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        DiagnosisAgentOutput(
            hypotheses=[],
            diagnostic_checks=[],
        )
    )

    result = agent.run(agent_input)

    assert result.hypotheses == []
    assert result.diagnostic_checks == []


def test_diagnostic_checks_without_hypotheses(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        DiagnosisAgentOutput(
            hypotheses=[],
            diagnostic_checks=[
                DiagnosticCheck(
                    check="Collect database metrics.",
                    purpose="Obtain additional diagnostic evidence.",
                    supporting_evidence_ids=[],
                )
            ],
        )
    )

    result = agent.run(agent_input)

    assert result.hypotheses == []
    assert len(result.diagnostic_checks) == 1


def test_no_current_evidence(
    agent, client
):
    agent_input = DiagnosisAgentInput(
        evidence=EvidenceAgentOutput(
            observations=[],
            evidence_gaps=[
                "Technical symptoms unavailable."
            ],
        ),
        historical_knowledge=[
            KnowledgeReference(
                document_id="historical_reference",
                text="Database overload may cause timeouts.",
            )
        ],
    )

    client.generate_structured.return_value = (
        DiagnosisAgentOutput(
            hypotheses=[],
            diagnostic_checks=[],
        )
    )

    result = agent.run(agent_input)

    assert result.hypotheses == []


def test_historical_reference_cannot_replace_evidence(
    agent, client
):
    agent_input = DiagnosisAgentInput(
        evidence=EvidenceAgentOutput(
            observations=[],
            evidence_gaps=[
                "Current technical evidence unavailable."
            ],
        ),
        historical_knowledge=[
            KnowledgeReference(
                document_id="database_reference",
                text="Database overload may cause timeouts.",
            )
        ],
    )

    client.generate_structured.return_value = (
        DiagnosisAgentOutput(
            hypotheses=[
                RootCauseHypothesis(
                    hypothesis_id="H1",
                    hypothesis="Possible database overload.",
                    supporting_evidence_ids=["E1"],
                    verification_required="Inspect database load.",
                )
            ]
        )
    )

    result = agent.run(agent_input)

    assert result.hypotheses == []

    assert result.diagnostic_checks

    assert all(
        not check.supporting_evidence_ids
        for check in result.diagnostic_checks
    )

    client.generate_structured.assert_not_called()

def test_diagnosis_without_historical_knowledge(
    agent, client, evidence, valid_output
):
    agent_input = DiagnosisAgentInput(
        evidence=evidence,
        historical_knowledge=[],
    )

    client.generate_structured.return_value = valid_output

    result = agent.run(agent_input)

    assert len(result.hypotheses) == 1


def test_connection_failure_propagated(
    agent, client, agent_input
):
    client.generate_structured.side_effect = (
        LLMConnectionError("Ollama unavailable.")
    )

    with pytest.raises(
        LLMConnectionError,
        match="Ollama unavailable",
    ):
        agent.run(agent_input)


def test_response_failure_propagated(
    agent, client, agent_input
):
    client.generate_structured.side_effect = (
        LLMResponseError("Invalid model output.")
    )

    with pytest.raises(
        LLMResponseError,
        match="Invalid model output",
    ):
        agent.run(agent_input)


def test_input_not_modified(
    agent, client, agent_input, valid_output
):
    original_input = agent_input.model_dump()

    client.generate_structured.return_value = valid_output

    agent.run(agent_input)

    assert agent_input.model_dump() == original_input


import pytest as _integrity_pytest
from src.agents import schemas as _integrity_schemas
from src.agents.validation import (
    validate_diagnosis_references as _integrity_validate,
)


def make_reference_integrity_evidence():
    return _integrity_schemas.EvidenceAgentOutput(
        observations=[
            {
                "evidence_id": "E1",
                "observation": "Connection pool reached capacity.",
                "source_excerpt": "Connection pool reached capacity.",
            },
            {
                "evidence_id": "E2",
                "observation": "Connection requests timed out.",
                "source_excerpt": "Connection requests timed out.",
            },
            {
                "evidence_id": "E3",
                "observation": "Database returned error 503.",
                "source_excerpt": "Database returned error 503.",
            },
        ],
        evidence_gaps=[
            "Connection release metrics unavailable."
        ],
    )


def make_reference_integrity_diagnosis(
    references,
    diagnostic_references=None,
):
    return _integrity_schemas.DiagnosisAgentOutput(
        hypotheses=[
            {
                "hypothesis_id": "H1",
                "hypothesis": "Possible connection exhaustion.",
                "supporting_evidence_ids": references,
                "verification_required": (
                    "Inspect connection release metrics."
                ),
            }
        ],
        diagnostic_checks=[
            {
                "check": "Inspect connection metrics.",
                "purpose": "Identify possible exhaustion.",
                "supporting_evidence_ids": (
                    ["E1"]
                    if diagnostic_references is None
                    else diagnostic_references
                ),
            }
        ],
    )


@_integrity_pytest.mark.parametrize(
    "references",
    [
        ["E1"],
        ["E2"],
        ["E3"],
        ["E1", "E2"],
        ["E2", "E3"],
        ["E3", "E1", "E2"],
    ],
)
def test_reference_integrity_contract_valid(references):
    evidence = make_reference_integrity_evidence()

    diagnosis = make_reference_integrity_diagnosis(
        references
    )

    _integrity_validate(evidence, diagnosis)

    assert (
        diagnosis.hypotheses[0].supporting_evidence_ids
        == references
    )


@_integrity_pytest.mark.parametrize(
    "references",
    [
        ["E4"],
        ["E10"],
        ["E999"],
        ["E1", "E4"],
        ["E4", "E1"],
        ["E1", "E2", "E999"],
        ["E999", "E1", "E2"],
    ],
)
def test_reference_integrity_contract_unknown(references):
    evidence = make_reference_integrity_evidence()

    diagnosis = make_reference_integrity_diagnosis(
        references
    )

    with _integrity_pytest.raises(ValueError):
        _integrity_validate(evidence, diagnosis)


@_integrity_pytest.mark.parametrize(
    "references",
    [
        [],
        ["E1"],
        ["E2"],
        ["E3"],
        ["E3", "E1"],
    ],
)
def test_reference_integrity_contract_diagnostic_valid(
    references,
):
    evidence = make_reference_integrity_evidence()

    diagnosis = make_reference_integrity_diagnosis(
        ["E1"],
        diagnostic_references=references,
    )

    _integrity_validate(evidence, diagnosis)

    assert (
        diagnosis.diagnostic_checks[0].supporting_evidence_ids
        == references
    )


@_integrity_pytest.mark.parametrize(
    "references",
    [
        ["E4"],
        ["E999"],
        ["E1", "E999"],
        ["E999", "E1"],
    ],
)
def test_reference_integrity_contract_diagnostic_invalid(
    references,
):
    evidence = make_reference_integrity_evidence()

    diagnosis = make_reference_integrity_diagnosis(
        ["E1"],
        diagnostic_references=references,
    )

    with _integrity_pytest.raises(ValueError):
        _integrity_validate(evidence, diagnosis)


def test_reference_integrity_contract_shared_evidence():
    evidence = make_reference_integrity_evidence()

    diagnosis = make_reference_integrity_diagnosis(
        ["E1", "E2"]
    )

    second = (
        _integrity_schemas.RootCauseHypothesis
        .model_validate(
            {
                **diagnosis.hypotheses[0].model_dump(),
                "hypothesis_id": "H2",
                "hypothesis": "Alternative possible cause.",
            }
        )
    )

    diagnosis = _integrity_schemas.DiagnosisAgentOutput(
        hypotheses=[
            diagnosis.hypotheses[0],
            second,
        ],
        diagnostic_checks=diagnosis.diagnostic_checks,
    )

    _integrity_validate(evidence, diagnosis)

    assert len(diagnosis.hypotheses) == 2


def test_reference_integrity_contract_second_invalid():
    evidence = make_reference_integrity_evidence()

    first = make_reference_integrity_diagnosis(
        ["E1"]
    ).hypotheses[0]

    second = _integrity_schemas.RootCauseHypothesis(
        hypothesis_id="H2",
        hypothesis="Alternative possible cause.",
        supporting_evidence_ids=["E999"],
        verification_required="Inspect metrics.",
    )

    diagnosis = _integrity_schemas.DiagnosisAgentOutput(
        hypotheses=[first, second],
        diagnostic_checks=[],
    )

    with _integrity_pytest.raises(ValueError):
        _integrity_validate(evidence, diagnosis)


def test_reference_integrity_contract_empty_evidence():
    evidence = _integrity_schemas.EvidenceAgentOutput(
        observations=[],
        evidence_gaps=["Additional evidence required."],
    )

    diagnosis = make_reference_integrity_diagnosis(
        ["E1"]
    )

    with _integrity_pytest.raises(ValueError):
        _integrity_validate(evidence, diagnosis)


def test_reference_integrity_contract_safe_abstention():
    evidence = _integrity_schemas.EvidenceAgentOutput(
        observations=[],
        evidence_gaps=["Additional evidence required."],
    )

    diagnosis = _integrity_schemas.DiagnosisAgentOutput()

    _integrity_validate(evidence, diagnosis)


def test_reference_integrity_contract_no_mutation():
    evidence = make_reference_integrity_evidence()

    diagnosis = make_reference_integrity_diagnosis(
        ["E3", "E1"]
    )

    before_evidence = evidence.model_dump_json()
    before_diagnosis = diagnosis.model_dump_json()

    _integrity_validate(evidence, diagnosis)

    assert evidence.model_dump_json() == before_evidence
    assert diagnosis.model_dump_json() == before_diagnosis
