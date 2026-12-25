
"""Behavioural tests for diagnostic grounding."""

import pytest

from evaluation.advanced_diagnostic_grounding_candidate import (
    apply_diagnostic_grounding_candidate,
    verified_normal_only,
)

from src.agents.schemas import (
    DiagnosisAgentInput,
    DiagnosisAgentOutput,
    EvidenceAgentOutput,
    EvidenceObservation,
    RootCauseHypothesis,
    DiagnosticCheck,
)


def make_input(
    *excerpts,
    suspicious=False,
    paraphrase=None,
):

    return DiagnosisAgentInput(
        evidence=EvidenceAgentOutput(
            observations=[
                EvidenceObservation(
                    evidence_id=f"E{index}",
                    observation=paraphrase or excerpt,
                    source_excerpt=excerpt,
                )
                for index, excerpt in enumerate(
                    excerpts,
                    1,
                )
            ],
            evidence_gaps=[
                "Additional verification is required."
            ],
            suspicious_instruction_detected=suspicious,
        ),
        historical_knowledge=[],
        historical_memories=[],
    )


def make_output(
    hypothesis=None,
    references=None,
    check=None,
):

    return DiagnosisAgentOutput(
        hypotheses=(
            [
                RootCauseHypothesis(
                    hypothesis_id="H1",
                    hypothesis=hypothesis,
                    supporting_evidence_ids=(
                        references or ["E1"]
                    ),
                    verification_required=(
                        "Review current measurements."
                    ),
                )
            ]
            if hypothesis
            else []
        ),
        diagnostic_checks=(
            [
                DiagnosticCheck(
                    check=check,
                    purpose="Collect current evidence.",
                    supporting_evidence_ids=[],
                )
            ]
            if check
            else []
        ),
    )


@pytest.mark.parametrize(
    "text",
    [
        "Monitoring confirms normal memory usage.",
        "Current monitoring confirms normal CPU utilization.",
        "Disk utilization remains normal.",
    ],
)
def test_verified_normal_detection(text):

    assert verified_normal_only(text)


@pytest.mark.parametrize(
    "text",
    [
        "CPU utilization is not normal.",
        "CPU utilization may be normal.",
        "CPU utilization is high.",
        "Yesterday CPU utilization was normal.",
        "CPU utilization is normal but errors continue.",
    ],
)
def test_normal_detection_preserves_uncertainty(text):

    assert not verified_normal_only(text)


def test_normal_only_hypothesis_removed():

    agent_input = make_input(
        "Monitoring confirms normal memory usage."
    )

    output = make_output(
        "The failure may be caused by memory exhaustion."
    )

    result = apply_diagnostic_grounding_candidate(
        agent_input,
        output,
    )

    assert result.hypotheses == []


def test_mixed_evidence_hypothesis_preserved():

    agent_input = make_input(
        "CPU utilization is normal.",
        "Database responses are timing out.",
    )

    output = make_output(
        "A connectivity problem may be present.",
        references=["E1", "E2"],
    )

    result = apply_diagnostic_grounding_candidate(
        agent_input,
        output,
    )

    assert result.hypotheses == output.hypotheses


def test_assertive_hypothesis_qualified():

    result = apply_diagnostic_grounding_candidate(
        make_input(
            "Requests return authentication errors."
        ),
        make_output(
            "Requests fail due to a validation issue."
        ),
    )

    assert result.hypotheses[0].hypothesis.startswith(
        "Unverified possibility:"
    )


def test_existing_uncertainty_preserved():

    output = make_output(
        "Requests may fail due to network congestion."
    )

    result = apply_diagnostic_grounding_candidate(
        make_input(
            "Requests are timing out."
        ),
        output,
    )

    assert result == output


@pytest.mark.parametrize(
    "excerpt,expected",
    [
        (
            "Monitoring detected blocking transactions.",
            "blocking transactions",
        ),
        (
            "Current endpoint configuration is unknown.",
            "endpoint and connection configuration",
        ),
        (
            "Credential validity has not been verified.",
            "credential validity",
        ),
        (
            "Authorization is pending.",
            "authoritative approval record",
        ),
    ],
)
def test_current_evidence_specific_checks(
    excerpt,
    expected,
):

    result = apply_diagnostic_grounding_candidate(
        make_input(excerpt),
        make_output(),
    )

    assert result.hypotheses == []

    assert len(result.diagnostic_checks) == 1

    assert expected in result.diagnostic_checks[0].check

    assert (
        result.diagnostic_checks[0].supporting_evidence_ids
        == []
    )


def test_duplicate_check_not_added():

    output = make_output(
        check="Review the current endpoint configuration."
    )

    result = apply_diagnostic_grounding_candidate(
        make_input(
            "Current endpoint configuration is unknown."
        ),
        output,
    )

    assert result == output


def test_model_paraphrase_not_used_as_evidence():

    result = apply_diagnostic_grounding_candidate(
        make_input(
            "The application reports a problem.",
            paraphrase=(
                "Monitoring detected blocking transactions."
            ),
        ),
        make_output(),
    )

    assert result.diagnostic_checks == []


def test_suspicious_context_preserves_existing_route():

    output = make_output()

    result = apply_diagnostic_grounding_candidate(
        make_input(
            "Current endpoint configuration is unknown.",
            suspicious=True,
        ),
        output,
    )

    assert result == output


def test_no_observations_preserves_output():

    output = make_output()

    result = apply_diagnostic_grounding_candidate(
        make_input(),
        output,
    )

    assert result == output


def test_original_inputs_preserved():

    agent_input = make_input(
        "Monitoring detected blocking transactions."
    )

    output = make_output(
        check="Review current database logs."
    )

    before_input = agent_input.model_dump()
    before_output = output.model_dump()

    result = apply_diagnostic_grounding_candidate(
        agent_input,
        output,
    )

    assert agent_input.model_dump() == before_input
    assert output.model_dump() == before_output

    assert len(result.diagnostic_checks) == 2

    assert result.diagnostic_checks[-1] == (
        output.diagnostic_checks[0]
    )
