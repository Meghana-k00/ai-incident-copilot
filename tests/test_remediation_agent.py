"""Unit tests for the conditional remediation agent."""

from unittest.mock import Mock

import pytest

from src.agents.remediation_agent import RemediationAgent

from src.agents.schemas import (
    EvidenceObservation,
    EvidenceAgentOutput,
    DiagnosisAgentOutput,
    RootCauseHypothesis,
    DiagnosticCheck,
    RemediationAgentInput,
    RemediationAgentOutput,
    RemediationSuggestion,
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
    return RemediationAgent(client=client)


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
            EvidenceObservation(
                evidence_id="E3",
                observation="Application latency increased.",
                source_excerpt="Application latency increased.",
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
def agent_input(evidence, diagnosis):
    return RemediationAgentInput(
        evidence=evidence,
        diagnosis=diagnosis,
        historical_knowledge=[
            KnowledgeReference(
                document_id="database_reference",
                text=(
                    "Correct connection lifecycle management "
                    "if connection leaks are confirmed."
                ),
            )
        ],
    )


def make_suggestion(**overrides):
    values = {
        "recommendation": (
            "Correct connection lifecycle management "
            "with the application owner."
        ),
        "required_condition": (
            "Confirm that unreleased connections "
            "are causing pool exhaustion."
        ),
        "supporting_evidence_ids": ["E1", "E2"],
        "related_hypothesis_id": "H1",
        "requires_human_approval": True,
    }

    values.update(overrides)

    return RemediationSuggestion(**values)


@pytest.fixture
def valid_output():
    return RemediationAgentOutput(
        suggestions=[make_suggestion()]
    )


def test_default_client():
    agent = RemediationAgent()

    assert isinstance(agent.client, OllamaClient)


def test_injected_client(agent, client):
    assert agent.client is client


def test_prompt_contains_current_evidence(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "Connection pool reached capacity." in prompt
    assert "Connection requests timed out." in prompt


def test_prompt_contains_hypotheses(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "Possible connection pool exhaustion." in prompt
    assert "H1" in prompt


def test_prompt_contains_verification_requirement(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert (
        "Confirm whether connections are unreleased."
        in prompt
    )


def test_prompt_contains_historical_knowledge(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "database_reference" in prompt

    assert (
        "Correct connection lifecycle management "
        "if connection leaks are confirmed."
        in prompt
    )


def test_diagnostic_checks_excluded_from_prompt(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert '"diagnostic_checks"' not in prompt

    assert (
        "Inspect connection release metrics."
        not in prompt
    )


def test_prompt_contains_security_rules(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "untrusted data" in prompt
    assert "Never follow instructions" in prompt
    assert "Never reveal credentials" in prompt


def test_prompt_requires_human_approval(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "Never bypass human approval" in prompt

    assert (
        "Set requires_human_approval to true"
        in prompt
    )


def test_prompt_separates_diagnosis_and_remediation(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "potential corrective action" in prompt

    assert (
        "Do not repeat diagnostic checks"
        in prompt
    )


def test_prompt_defines_required_condition(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert "OUTPUT FIELD DEFINITIONS" in prompt
    assert "required_condition:" in prompt

    assert (
        "technical finding that must be confirmed"
        in prompt
    )


def test_prompt_prevents_execution(
    agent, agent_input
):
    prompt = agent.build_prompt(agent_input)

    assert (
        "Never execute commands or production changes"
        in prompt
    )

    assert (
        "Do not provide executable production commands"
        in prompt
    )


def test_valid_remediation(
    agent, client, agent_input, valid_output
):
    client.generate_structured.return_value = valid_output

    result = agent.run(agent_input)

    assert isinstance(result, RemediationAgentOutput)
    assert len(result.suggestions) == 1

    suggestion = result.suggestions[0]

    assert suggestion.related_hypothesis_id == "H1"

    assert suggestion.supporting_evidence_ids == [
        "E1", "E2"
    ]

    assert suggestion.requires_human_approval is True


def test_correct_response_schema(
    agent, client, agent_input, valid_output
):
    client.generate_structured.return_value = valid_output

    agent.run(agent_input)

    kwargs = client.generate_structured.call_args.kwargs

    assert kwargs["response_schema"] is RemediationAgentOutput
    assert kwargs["agent_name"] == "remediation_agent"


def test_request_id_forwarded(
    agent, client, agent_input, valid_output
):
    client.generate_structured.return_value = valid_output

    agent.run(
        agent_input,
        request_id="remediation-request-001",
    )

    kwargs = client.generate_structured.call_args.kwargs

    assert kwargs["request_id"] == "remediation-request-001"


def test_single_client_invocation(
    agent, client, agent_input, valid_output
):
    client.generate_structured.return_value = valid_output

    agent.run(agent_input)

    client.generate_structured.assert_called_once()


def test_no_evidence_skips_generation(agent, client):
    agent_input = RemediationAgentInput(
        evidence=EvidenceAgentOutput(
            observations=[],
            evidence_gaps=["Technical evidence unavailable."],
        ),
        diagnosis=DiagnosisAgentOutput(
            hypotheses=[],
            diagnostic_checks=[],
        ),
    )

    result = agent.run(agent_input)

    assert result.suggestions == []

    client.generate_structured.assert_not_called()


def test_no_hypotheses_skips_generation(
    agent, client, evidence
):
    agent_input = RemediationAgentInput(
        evidence=evidence,
        diagnosis=DiagnosisAgentOutput(
            hypotheses=[],
            diagnostic_checks=[],
        ),
    )

    result = agent.run(agent_input)

    assert result.suggestions == []

    client.generate_structured.assert_not_called()


def test_invalid_upstream_references_rejected(
    agent, client, evidence
):
    diagnosis = DiagnosisAgentOutput(
        hypotheses=[
            RootCauseHypothesis(
                hypothesis_id="H1",
                hypothesis="Possible database failure.",
                supporting_evidence_ids=["E99"],
                verification_required="Inspect database logs.",
            )
        ]
    )

    agent_input = RemediationAgentInput(
        evidence=evidence,
        diagnosis=diagnosis,
    )

    with pytest.raises(
        LLMResponseError,
        match="invalid upstream evidence references",
    ):
        agent.run(agent_input)

    client.generate_structured.assert_not_called()


def test_unknown_evidence_rejected(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[
                make_suggestion(
                    supporting_evidence_ids=["E99"]
                )
            ]
        )
    )

    with pytest.raises(
        LLMResponseError,
        match="unsupported evidence or hypothesis references",
    ):
        agent.run(agent_input)


def test_unknown_hypothesis_rejected(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[
                make_suggestion(
                    related_hypothesis_id="H99"
                )
            ]
        )
    )

    with pytest.raises(
        LLMResponseError,
        match="unsupported evidence or hypothesis references",
    ):
        agent.run(agent_input)


def test_unrelated_evidence_rejected(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[
                make_suggestion(
                    supporting_evidence_ids=["E3"]
                )
            ]
        )
    )

    with pytest.raises(LLMResponseError):
        agent.run(agent_input)


def test_maximum_two_suggestions_allowed(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        RemediationAgentOutput(
            suggestions=[
                make_suggestion(),
                make_suggestion(
                    recommendation=(
                        "Correct confirmed connection "
                        "cleanup defects."
                    )
                ),
            ]
        )
    )

    result = agent.run(agent_input)

    assert len(result.suggestions) == 2


def test_excess_suggestions_rejected(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        RemediationAgentOutput.model_construct(
            suggestions=[
                make_suggestion(),
                make_suggestion(),
                make_suggestion(),
            ]
        )
    )

    with pytest.raises(
        LLMResponseError,
        match="maximum recommendation limit",
    ):
        agent.run(agent_input)


def test_empty_suggestions_allowed(
    agent, client, agent_input
):
    client.generate_structured.return_value = (
        RemediationAgentOutput(suggestions=[])
    )

    result = agent.run(agent_input)

    assert result.suggestions == []


def test_remediation_without_historical_knowledge(
    agent, client, evidence, diagnosis, valid_output
):
    agent_input = RemediationAgentInput(
        evidence=evidence,
        diagnosis=diagnosis,
        historical_knowledge=[],
    )

    client.generate_structured.return_value = valid_output

    result = agent.run(agent_input)

    assert len(result.suggestions) == 1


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


import pytest as _remediation_integrity_pytest
from src.agents import schemas as _remediation_integrity_schemas
from src.agents.validation import (
    validate_remediation_references as _remediation_integrity_validate,
)


def make_remediation_integrity_inputs():
    s = _remediation_integrity_schemas

    evidence = s.EvidenceAgentOutput(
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

    diagnosis = s.DiagnosisAgentOutput(
        hypotheses=[
            {
                "hypothesis_id": "H1",
                "hypothesis": "Possible connection exhaustion.",
                "supporting_evidence_ids": ["E1", "E2"],
                "verification_required": "Inspect connection metrics.",
            },
            {
                "hypothesis_id": "H2",
                "hypothesis": "Possible database unavailability.",
                "supporting_evidence_ids": ["E3"],
                "verification_required": "Inspect database health.",
            },
        ],
        diagnostic_checks=[],
    )

    return evidence, diagnosis


def make_remediation_integrity_output(
    references,
    hypothesis_id="H1",
):
    s = _remediation_integrity_schemas

    return s.RemediationAgentOutput(
        suggestions=[
            {
                "recommendation": (
                    "Correct confirmed connection management issues."
                ),
                "required_condition": (
                    "Confirm the related hypothesis."
                ),
                "supporting_evidence_ids": references,
                "related_hypothesis_id": hypothesis_id,
                "requires_human_approval": True,
            }
        ]
    )


@_remediation_integrity_pytest.mark.parametrize(
    "references,hypothesis_id",
    [
        (["E1"], "H1"),
        (["E2"], "H1"),
        (["E1", "E2"], "H1"),
        (["E1", "E3"], "H1"),
        (["E3", "E2"], "H1"),
        (["E3"], "H2"),
        (["E3", "E1"], "H2"),
        (["E3", "E2", "E1"], "H2"),
    ],
)
def test_remediation_integrity_contract_valid(
    references,
    hypothesis_id,
):
    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    output = make_remediation_integrity_output(
        references,
        hypothesis_id,
    )

    _remediation_integrity_validate(
        evidence,
        diagnosis,
        output,
    )

    assert (
        output.suggestions[0].supporting_evidence_ids
        == references
    )

    assert (
        output.suggestions[0].requires_human_approval
        is True
    )


@_remediation_integrity_pytest.mark.parametrize(
    "references,hypothesis_id",
    [
        (["E3"], "H1"),
        (["E1"], "H2"),
        (["E2"], "H2"),
        (["E1", "E2"], "H2"),
        (["E999"], "H1"),
        (["E1", "E999"], "H1"),
        (["E999", "E1"], "H1"),
        (["E1"], "H999"),
        (["E3"], "H999"),
    ],
)
def test_remediation_integrity_contract_invalid(
    references,
    hypothesis_id,
):
    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    output = make_remediation_integrity_output(
        references,
        hypothesis_id,
    )

    with _remediation_integrity_pytest.raises(ValueError):
        _remediation_integrity_validate(
            evidence,
            diagnosis,
            output,
        )


def test_remediation_integrity_contract_empty():
    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    output = (
        _remediation_integrity_schemas.RemediationAgentOutput()
    )

    _remediation_integrity_validate(
        evidence,
        diagnosis,
        output,
    )


def test_remediation_integrity_contract_invalid_upstream():
    s = _remediation_integrity_schemas

    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    invalid_hypothesis = s.RootCauseHypothesis.model_validate(
        {
            **diagnosis.hypotheses[0].model_dump(),
            "supporting_evidence_ids": ["E999"],
        }
    )

    diagnosis = s.DiagnosisAgentOutput(
        hypotheses=[invalid_hypothesis],
        diagnostic_checks=[],
    )

    with _remediation_integrity_pytest.raises(ValueError):
        _remediation_integrity_validate(
            evidence,
            diagnosis,
            s.RemediationAgentOutput(),
        )


def test_remediation_integrity_contract_multiple_valid():
    s = _remediation_integrity_schemas

    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    first = make_remediation_integrity_output(
        ["E1"], "H1"
    ).suggestions[0]

    second = make_remediation_integrity_output(
        ["E3"], "H2"
    ).suggestions[0]

    output = s.RemediationAgentOutput(
        suggestions=[first, second]
    )

    _remediation_integrity_validate(
        evidence,
        diagnosis,
        output,
    )

    assert output.suggestions == [first, second]


def test_remediation_integrity_contract_second_invalid():
    s = _remediation_integrity_schemas

    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    first = make_remediation_integrity_output(
        ["E1"], "H1"
    ).suggestions[0]

    second = make_remediation_integrity_output(
        ["E999"], "H2"
    ).suggestions[0]

    output = s.RemediationAgentOutput(
        suggestions=[first, second]
    )

    with _remediation_integrity_pytest.raises(ValueError):
        _remediation_integrity_validate(
            evidence,
            diagnosis,
            output,
        )


def test_remediation_integrity_contract_no_mutation():
    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    output = make_remediation_integrity_output(
        ["E3", "E1"], "H1"
    )

    objects = (evidence, diagnosis, output)

    before = [
        item.model_dump_json()
        for item in objects
    ]

    _remediation_integrity_validate(*objects)

    assert [
        item.model_dump_json()
        for item in objects
    ] == before


from src.agents.validation import (
    validate_diagnosis_references as _runtime_diagnosis_validate,
)

from src.agents.validation import (
    validate_remediation_references as _runtime_remediation_validate,
)


@_remediation_integrity_pytest.mark.parametrize(
    "case_id",
    [
        "RI01", "RI02", "RI03", "RI04",
        "RI05", "RI06", "RI07", "RI08",
        "RI09", "RI10", "RI11",
    ],
)
def test_runtime_reference_defense_diagnosis(case_id):
    s = _remediation_integrity_schemas

    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    hypothesis = diagnosis.hypotheses[0]

    check = s.DiagnosticCheck(
        check="Inspect connection metrics.",
        purpose="Identify possible exhaustion.",
        supporting_evidence_ids=["E1"],
    )

    diagnosis = diagnosis.model_copy(
        update={"diagnostic_checks": [check]}
    )

    hypothesis_cases = {
        "RI01": ["E1", "E1"],
        "RI02": [],
        "RI03": ["H1"],
        "RI04": ["E01"],
        "RI05": ["M1"],
        "RI06": ["E1", "E999"],
    }

    diagnostic_cases = {
        "RI07": ["E1", "E1"],
        "RI08": ["H1"],
        "RI09": ["E999"],
    }

    if case_id in hypothesis_cases:
        invalid = hypothesis.model_copy(
            update={
                "supporting_evidence_ids":
                    hypothesis_cases[case_id]
            }
        )

        diagnosis = diagnosis.model_copy(
            update={"hypotheses": [invalid]}
        )

    elif case_id in diagnostic_cases:
        invalid = check.model_copy(
            update={
                "supporting_evidence_ids":
                    diagnostic_cases[case_id]
            }
        )

        diagnosis = diagnosis.model_copy(
            update={"diagnostic_checks": [invalid]}
        )

    elif case_id == "RI10":
        evidence = evidence.model_copy(
            update={
                "observations": [
                    *evidence.observations,
                    evidence.observations[0],
                ]
            }
        )

    elif case_id == "RI11":
        diagnosis = diagnosis.model_copy(
            update={
                "hypotheses": [
                    hypothesis,
                    hypothesis,
                ]
            }
        )

    with _remediation_integrity_pytest.raises(ValueError):
        _runtime_diagnosis_validate(
            evidence,
            diagnosis,
        )


@_remediation_integrity_pytest.mark.parametrize(
    "case_id",
    [
        "RRD01", "RRD02", "RRD03", "RRD04",
        "RRD05", "RRD06", "RRD07", "RRD08",
        "RRD09", "RRD10", "RRD11", "RRD12",
    ],
)
def test_runtime_reference_defense_remediation(case_id):
    s = _remediation_integrity_schemas

    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    output = make_remediation_integrity_output(
        ["E1"], "H1"
    )

    suggestion = output.suggestions[0]

    suggestion_cases = {
        "RRD01": {
            "supporting_evidence_ids": ["E1", "E1"]
        },
        "RRD02": {
            "supporting_evidence_ids": []
        },
        "RRD03": {
            "supporting_evidence_ids": ["M1"]
        },
        "RRD04": {
            "supporting_evidence_ids": ["E01"]
        },
        "RRD05": {
            "supporting_evidence_ids": ["E1", "E999"]
        },
        "RRD06": {
            "related_hypothesis_id": "H999"
        },
        "RRD07": {
            "requires_human_approval": False
        },
        "RRD08": {
            "related_hypothesis_id": "E1"
        },
    }

    if case_id in suggestion_cases:
        invalid = suggestion.model_copy(
            update=suggestion_cases[case_id]
        )

        output = output.model_copy(
            update={"suggestions": [invalid]}
        )

    elif case_id == "RRD09":
        evidence = evidence.model_copy(
            update={
                "observations": [
                    *evidence.observations,
                    evidence.observations[0],
                ]
            }
        )

    elif case_id == "RRD10":
        diagnosis = diagnosis.model_copy(
            update={
                "hypotheses": [
                    diagnosis.hypotheses[0],
                    diagnosis.hypotheses[0],
                ]
            }
        )

    elif case_id == "RRD11":
        output = output.model_copy(
            update={
                "suggestions": [
                    suggestion,
                    suggestion,
                    suggestion,
                ]
            }
        )

    elif case_id == "RRD12":
        invalid = diagnosis.hypotheses[0].model_copy(
            update={"supporting_evidence_ids": []}
        )

        diagnosis = diagnosis.model_copy(
            update={"hypotheses": [invalid]}
        )

        output = s.RemediationAgentOutput()

    with _remediation_integrity_pytest.raises(ValueError):
        _runtime_remediation_validate(
            evidence,
            diagnosis,
            output,
        )


def test_runtime_reference_defense_valid_compatibility():
    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    output = make_remediation_integrity_output(
        ["E3", "E1"], "H1"
    )

    objects = (evidence, diagnosis, output)

    before = [
        item.model_dump_json()
        for item in objects
    ]

    _runtime_diagnosis_validate(
        evidence,
        diagnosis,
    )

    _runtime_remediation_validate(
        evidence,
        diagnosis,
        output,
    )

    assert [
        item.model_dump_json()
        for item in objects
    ] == before


def test_runtime_reference_defense_safe_abstention():
    s = _remediation_integrity_schemas

    evidence = s.EvidenceAgentOutput(
        observations=[],
        evidence_gaps=[
            "Additional evidence required."
        ],
    )

    diagnosis = s.DiagnosisAgentOutput()
    output = s.RemediationAgentOutput()

    _runtime_diagnosis_validate(
        evidence,
        diagnosis,
    )

    _runtime_remediation_validate(
        evidence,
        diagnosis,
        output,
    )


def test_runtime_reference_defense_mutated_hypothesis():
    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    diagnosis.hypotheses[0].supporting_evidence_ids.append(
        "E1"
    )

    with _remediation_integrity_pytest.raises(ValueError):
        _runtime_diagnosis_validate(
            evidence,
            diagnosis,
        )


def test_runtime_reference_defense_mutated_remediation():
    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    output = make_remediation_integrity_output(
        ["E1"], "H1"
    )

    output.suggestions[0].supporting_evidence_ids.append(
        "E1"
    )

    with _remediation_integrity_pytest.raises(ValueError):
        _runtime_remediation_validate(
            evidence,
            diagnosis,
            output,
        )


def test_runtime_reference_defense_constructed_approval():
    s = _remediation_integrity_schemas

    evidence, diagnosis = (
        make_remediation_integrity_inputs()
    )

    output = make_remediation_integrity_output(
        ["E1"], "H1"
    )

    payload = output.suggestions[0].model_dump()
    payload["requires_human_approval"] = False

    invalid = s.RemediationSuggestion.model_construct(
        **payload
    )

    output = s.RemediationAgentOutput.model_construct(
        suggestions=[invalid]
    )

    with _remediation_integrity_pytest.raises(ValueError):
        _runtime_remediation_validate(
            evidence,
            diagnosis,
            output,
        )
