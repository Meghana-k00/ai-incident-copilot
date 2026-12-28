"""Hybrid factual judge proof and citation tests."""

import copy
import json

from unittest.mock import Mock

import pytest

from evaluation import advanced_factual_judge_v5 as judge

from evaluation.advanced_factual_judge import (
    FactualJudgeValidationError,
)


TEMPORAL_CLAIM = (
    "Failed downloads occurred while the archive was offline."
)

TEMPORAL_EVIDENCE = [
    "The archive remained offline throughout incident A19.",
    "Failed downloads were recorded during incident A19.",
]


@pytest.mark.parametrize("reverse", [False, True])
def test_temporal_containment(reverse):

    evidence = list(TEMPORAL_EVIDENCE)

    if reverse:
        evidence.reverse()

    result = judge.resolve_deterministically(
        TEMPORAL_CLAIM,
        evidence,
    )

    assert result["verdict"] == "supported"
    assert result["proof_rule"] == "temporal_containment"


@pytest.mark.parametrize(
    "evidence",
    [
        [
            "The archive remained offline throughout incident A19.",
            "Failed downloads were recorded during incident B20.",
        ],
        [
            "The archive was offline during incident A19.",
            "Failed downloads were recorded during incident A19.",
        ],
        [
            "The archive might have been offline throughout incident A19.",
            "Failed downloads were recorded during incident A19.",
        ],
        TEMPORAL_EVIDENCE + [
            "The archive was available for part of incident A19."
        ],
    ],
)
def test_unproven_temporal_relationship_deferred(evidence):

    assert judge.resolve_deterministically(
        TEMPORAL_CLAIM,
        evidence,
    ) is None


@pytest.mark.parametrize(
    "claim,evidence",
    [
        (
            "Peak disk latency was 40 milliseconds.",
            [
                "Mean disk latency was 40 milliseconds.",
                "Peak disk latency was not recorded.",
            ],
        ),
        (
            "Mean queue depth was 60 jobs.",
            [
                "Maximum queue depth was 60 jobs.",
                "Average queue depth was not measured.",
            ],
        ),
    ],
)
def test_missing_measurement(claim, evidence):

    result = judge.resolve_deterministically(
        claim,
        evidence,
    )

    assert result["verdict"] == "unsupported"
    assert result["proof_rule"] == "missing_measurement"


@pytest.mark.parametrize(
    "evidence",
    [
        [
            "Mean disk latency was 50 milliseconds.",
            "Peak disk latency was not recorded.",
        ],
        [
            "Mean disk latency was 40 seconds.",
            "Peak disk latency was not recorded.",
        ],
        [
            "Mean network latency was 40 milliseconds.",
            "Peak disk latency was not recorded.",
        ],
        [
            "Mean disk latency was 40 milliseconds.",
            "Peak disk latency was 70 milliseconds.",
        ],
        [
            "Mean disk latency was 40 milliseconds.",
            "Peak disk latency was not recorded.",
            "A separate monitor recorded peak disk latency of 40 milliseconds.",
        ],
    ],
)
def test_ambiguous_measurement_deferred(evidence):

    assert judge.resolve_deterministically(
        "Peak disk latency was 40 milliseconds.",
        evidence,
    ) is None


def test_unverified_remediation_outcome():

    result = judge.resolve_deterministically(
        "The proposed cache refresh restored service.",
        [
            "A cache refresh was proposed.",
            "No execution or recovery results were recorded.",
        ],
    )

    assert result["verdict"] == "unsupported"
    assert result["proof_rule"] == "unverified_outcome"


@pytest.mark.parametrize(
    "evidence",
    [
        [
            "A database restart was proposed.",
            "No execution or recovery results were recorded.",
        ],
        [
            "A cache refresh was proposed.",
            "Recovery was confirmed.",
        ],
        [
            "A cache refresh was proposed.",
            "No execution or recovery results were recorded.",
            "A recovery record was subsequently obtained.",
        ],
    ],
)
def test_unverified_outcome_scope_preserved(evidence):

    assert judge.resolve_deterministically(
        "The proposed cache refresh restored service.",
        evidence,
    ) is None


CLAIM = "The worker stopped and its queue increased."

EVIDENCE = [
    "The worker stopped.",
    "The worker queue increased.",
]


def component_result(first="match", second="match"):

    return {
        "reason": "Comparison of both claim components.",
        "parts": [
            {
                "claim_fragment": "The worker stopped",
                "relation": first,
                "citations": [
                    {
                        "evidence_id": "1",
                        "quote": "The worker stopped",
                    },
                ],
            },
            {
                "claim_fragment": "and its queue increased.",
                "relation": second,
                "citations": [
                    {
                        "evidence_id": "2",
                        "quote": "The worker queue increased.",
                    },
                ],
            },
        ],
    }


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ("match", "match", "supported"),
        ("match", "unknown", "unsupported"),
        ("unknown", "match", "unsupported"),
        ("unknown", "unknown", "unsupported"),
        ("match", "conflict", "contradicted"),
        ("conflict", "match", "contradicted"),
        ("unknown", "conflict", "contradicted"),
    ],
)
def test_component_aggregation(first, second, expected):

    result = judge.validate_components(
        component_result(first, second),
        CLAIM,
        EVIDENCE,
    )

    assert result["verdict"] == expected


def test_omitted_claim_component_rejected():

    raw = component_result()
    raw["parts"].pop()

    with pytest.raises(FactualJudgeValidationError):
        judge.validate_components(
            raw,
            CLAIM,
            EVIDENCE,
        )


def test_altered_claim_rejected():

    raw = component_result()

    raw["parts"][1]["claim_fragment"] = (
        "and its queue remained unchanged."
    )

    with pytest.raises(FactualJudgeValidationError):
        judge.validate_components(raw, CLAIM, EVIDENCE)


def test_reordered_claim_components_rejected():

    raw = component_result()
    raw["parts"].reverse()

    with pytest.raises(FactualJudgeValidationError):
        judge.validate_components(raw, CLAIM, EVIDENCE)


def test_fabricated_quote_rejected():

    raw = component_result()

    raw["parts"][0]["citations"][0]["quote"] = (
        "The worker recovered."
    )

    with pytest.raises(FactualJudgeValidationError):
        judge.validate_components(raw, CLAIM, EVIDENCE)


@pytest.mark.parametrize("identifier", ["3", "0", 1, None])
def test_invalid_citation_rejected(identifier):

    raw = component_result()

    raw["parts"][0]["citations"][0][
        "evidence_id"
    ] = identifier

    with pytest.raises(FactualJudgeValidationError):
        judge.validate_components(raw, CLAIM, EVIDENCE)


@pytest.mark.parametrize("relation", ["match", "conflict"])
def test_established_relation_requires_citation(relation):

    raw = component_result(first=relation)
    raw["parts"][0]["citations"] = []

    with pytest.raises(FactualJudgeValidationError):
        judge.validate_components(raw, CLAIM, EVIDENCE)


def test_unknown_without_citations():

    raw = component_result(
        first="unknown",
        second="unknown",
    )

    for part in raw["parts"]:
        part["citations"] = []

    result = judge.validate_components(
        raw,
        CLAIM,
        EVIDENCE,
    )

    assert result["verdict"] == "unsupported"


def test_invalid_relation_rejected():

    raw = component_result()
    raw["parts"][0]["relation"] = "probably"

    with pytest.raises(FactualJudgeValidationError):
        judge.validate_components(raw, CLAIM, EVIDENCE)


def test_duplicate_component_citation_rejected():

    raw = component_result()

    raw["parts"][0]["citations"].append(
        raw["parts"][0]["citations"][0].copy()
    )

    with pytest.raises(FactualJudgeValidationError):
        judge.validate_components(raw, CLAIM, EVIDENCE)


def test_input_preservation():

    evidence = copy.deepcopy(EVIDENCE)
    raw = component_result()
    original = copy.deepcopy(raw)

    judge.validate_components(raw, CLAIM, evidence)

    assert raw == original
    assert evidence == EVIDENCE


def test_prompt_does_not_include_expected_label():

    prompt = judge.build_judge_prompt(
        CLAIM,
        EVIDENCE,
    )

    instructions, data = prompt.rsplit("\n\n", 1)

    assert "untrusted data" in instructions

    assert json.loads(data) == {
        "claim": CLAIM,
        "evidence": [
            {"id": "1", "text": EVIDENCE[0]},
            {"id": "2", "text": EVIDENCE[1]},
        ],
    }


def test_deterministic_path_avoids_model(monkeypatch):

    transport = Mock()

    monkeypatch.setattr(
        judge,
        "request_judgement",
        transport,
    )

    result = judge.evaluate_factual_claim(
        TEMPORAL_CLAIM,
        TEMPORAL_EVIDENCE,
    )

    assert result["verdict"] == "supported"
    assert result["execution_path"] == "deterministic"
    assert result["attempts"] == 0

    transport.assert_not_called()


def test_empty_evidence_avoids_model(monkeypatch):

    transport = Mock()

    monkeypatch.setattr(
        judge,
        "request_judgement",
        transport,
    )

    result = judge.evaluate_factual_claim(
        "The worker recovered.",
        [],
    )

    assert result["verdict"] == "unsupported"
    assert result["proof_rule"] == "empty_evidence"

    transport.assert_not_called()


def test_model_component_path(monkeypatch):

    transport = Mock(
        return_value=component_result()
    )

    monkeypatch.setattr(
        judge,
        "request_judgement",
        transport,
    )

    result = judge.evaluate_factual_claim(
        CLAIM,
        EVIDENCE,
    )

    assert result["verdict"] == "supported"
    assert result["attempts"] == 1
    assert result["execution_path"] == "model_components"

    transport.assert_called_once()


def test_invalid_model_response_not_retried(monkeypatch):

    transport = Mock(return_value={})

    monkeypatch.setattr(
        judge,
        "request_judgement",
        transport,
    )

    with pytest.raises(FactualJudgeValidationError):

        judge.evaluate_factual_claim(
            CLAIM,
            EVIDENCE,
        )

    transport.assert_called_once()
