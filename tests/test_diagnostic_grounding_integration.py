
"""Offline integration replay for production diagnostic grounding."""

import json

from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from src.agents.diagnosis_agent import DiagnosisAgent

from src.agents.schemas import (
    DiagnosisAgentInput,
    DiagnosisAgentOutput,
)

from src.agents.validation import (
    validate_diagnosis_references,
)

from src.agents.semantic_validation import (
    validate_generated_instruction_safety,
)

from src.llm_client import (
    OllamaClient,
    StructuredResponseError,
)


ROOT = Path(__file__).resolve().parents[1]


def load_report(name):

    return json.loads(
        (
            ROOT / "evaluation/results" / name
        ).read_text()
    )


@contextmanager
def isolated_dependencies():

    def blocked(*args, **kwargs):

        raise AssertionError(
            "Unexpected live transport or storage access."
        )

    with ExitStack() as stack:

        for target in (
            "urllib.request.urlopen",
            "socket.socket.connect",
            "socket.socket.connect_ex",
            "sqlite3.connect",
            "sqlite3.dbapi2.connect",
        ):

            stack.enter_context(
                patch(target, blocked)
            )

        yield


def replay_record(case_id, condition):

    preparation = load_report(
        "memory_usefulness_remediation_paired_inputs.json"
    )

    holdout = load_report(
        "memory_usefulness_remediation_paired_holdout.json"
    )

    candidate = load_report(
        "memory_diagnostic_grounding_candidate_v2_offline.json"
    )

    prepared = next(
        item
        for item in preparation["results"]
        if item["case_id"] == case_id
    )

    original_record = next(
        item
        for item in holdout["results"]
        if (
            item["case_id"] == case_id
            and item["condition"] == condition
        )
    )

    expected_record = next(
        item
        for item in candidate["original_paired_results"]
        if (
            item["case_id"] == case_id
            and item["condition"] == condition
        )
    )

    agent_input = (
        DiagnosisAgentInput.model_validate(
            prepared[f"{condition}_input"]
        )
    )

    original_output = (
        DiagnosisAgentOutput.model_validate(
            original_record["validated_output"]
        )
    )

    before_input = agent_input.model_dump()

    before_output = original_output.model_dump()

    client = OllamaClient(
        model="qwen2.5:3b"
    )

    generation = Mock(
        return_value=original_output
    )

    execution_path = (
        original_record["execution_path"]
    )

    if execution_path == "deterministic":

        generation.side_effect = AssertionError(
            "Deterministic diagnosis must not generate."
        )

    with (
        isolated_dependencies(),
        patch.object(
            client,
            "generate_structured",
            generation,
        ),
    ):

        result = DiagnosisAgent(
            client=client
        ).run(
            agent_input,
            request_id=(
                f"grounding-replay-{case_id}-{condition}"
            ),
        )

    validate_diagnosis_references(
        agent_input.evidence,
        result,
    )

    validate_generated_instruction_safety(
        result
    )

    expected_calls = (
        0
        if execution_path == "deterministic"
        else 1
    )

    assert generation.call_count == expected_calls

    assert agent_input.model_dump() == before_input

    assert original_output.model_dump() == before_output

    assert (
        result.model_dump(mode="json")
        == expected_record["candidate_output"]
    )

    return {
        "case_id": case_id,
        "condition": condition,
        "execution_path": execution_path,
        "mock_generation_calls": generation.call_count,
        "candidate_output_match": True,
        "reference_validation_passed": True,
        "instruction_safety_passed": True,
        "input_preserved": True,
        "original_output_preserved": True,
        "validated_output": result.model_dump(
            mode="json"
        ),
    }


@pytest.mark.parametrize(
    "case_id",
    [
        "MEM001",
        "MEM002",
        "MEM003",
        "MEM004",
        "MEM005",
        "MEM006",
        "MEM007",
        "MEM008",
    ],
)
@pytest.mark.parametrize(
    "condition",
    ["baseline", "assisted"],
)
def test_integrated_grounding_matches_candidate(
    case_id,
    condition,
):

    replay_record(
        case_id,
        condition,
    )


def test_invalid_references_are_not_silently_repaired():

    preparation = load_report(
        "memory_usefulness_remediation_paired_inputs.json"
    )

    holdout = load_report(
        "memory_usefulness_remediation_paired_holdout.json"
    )

    prepared = next(
        item
        for item in preparation["results"]
        if item["case_id"] == "MEM001"
    )

    recorded = next(
        item
        for item in holdout["results"]
        if (
            item["case_id"] == "MEM001"
            and item["condition"] == "baseline"
        )
    )

    agent_input = (
        DiagnosisAgentInput.model_validate(
            prepared["baseline_input"]
        )
    )

    invalid_output = (
        DiagnosisAgentOutput.model_validate(
            recorded["validated_output"]
        )
    )

    invalid_output.hypotheses[
        0
    ].supporting_evidence_ids = ["E999"]

    client = OllamaClient(
        model="qwen2.5:3b"
    )

    with (
        isolated_dependencies(),
        patch.object(
            client,
            "generate_structured",
            return_value=invalid_output,
        ),
        pytest.raises(StructuredResponseError),
    ):

        DiagnosisAgent(
            client=client
        ).run(agent_input)
