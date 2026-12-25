"""V6 deterministic proof and fallback tests."""

import pytest

from evaluation import advanced_factual_judge_v6 as v6


@pytest.mark.parametrize(
    "operator,limit,actual,expected",
    [
        ("exceeded", "80", "120", "supported"),
        ("exceeded", "80", "80", "contradicted"),
        ("was at least", "80", "80", "supported"),
        ("was at most", "80", "90", "contradicted"),
        ("was below", "80", "79.5", "supported"),
        ("was less than", "80", "80", "contradicted"),
    ],
)
def test_numeric_threshold(
    operator, limit, actual, expected
):

    result = v6.resolve_new_proof(
        f"The observed request latency "
        f"{operator} {limit} milliseconds.",
        [
            f"The measured request latency "
            f"was {actual} milliseconds."
        ],
    )

    assert result["verdict"] == expected


@pytest.mark.parametrize(
    "evidence",
    [
        ["The measured request latency was 3 seconds."],
        ["The measured database latency was 120 milliseconds."],
        ["The measured mean request latency was 120 milliseconds."],
        ["The estimated request latency was 120 milliseconds."],
        ["The measured request latency was approximately 120 milliseconds."],
        [
            "The measured request latency was 120 milliseconds.",
            "The measured request latency was 30 milliseconds.",
        ],
        [
            "The measured request latency for the specified "
            "connection was 120 milliseconds."
        ],
    ],
)
def test_numeric_scope_abstention(evidence):

    assert v6.resolve_new_proof(
        "The observed request latency exceeded 80 milliseconds.",
        evidence,
    ) is None


def test_numeric_specific_request():

    result = v6.resolve_new_proof(
        "The observed request latency exceeded 80 milliseconds.",
        [
            "The measured request latency for the specified "
            "request was 120 milliseconds."
        ],
    )

    assert result["verdict"] == "supported"


def interval_result(
    event_start,
    event_end,
    event_date="2026-11-15",
):

    return v6.resolve_new_proof(
        "The data export ran while the backup window was active.",
        [
            "The backup window ran from 09:00 until "
            "11:00 UTC on 2026-11-15.",

            f"The data export ran from {event_start} until "
            f"{event_end} UTC on {event_date}.",
        ],
    )


@pytest.mark.parametrize(
    "start,end,expected",
    [
        ("12:00", "13:00", "contradicted"),
        ("06:00", "07:00", "contradicted"),
        ("09:30", "10:30", "supported"),
        ("10:30", "11:30", None),
        ("11:00", "12:00", None),
        ("23:00", "01:00", None),
        ("25:00", "26:00", None),
        ("10:00", "10:00", None),
    ],
)
def test_interval_boundaries(start, end, expected):

    result = interval_result(start, end)

    if expected is None:
        assert result is None

    else:
        assert result["verdict"] == expected


def test_interval_different_dates():

    assert interval_result(
        "12:00",
        "13:00",
        "2026-11-16",
    ) is None


CLAIM = (
    "Service Cedar stopped accepting requests "
    "and its connection count decreased."
)

FIRST = (
    "Service Cedar stopped accepting requests "
    "during incident X25."
)


def test_matching_entity_and_scope():

    result = v6.resolve_new_proof(
        CLAIM,
        [
            FIRST,
            "The connection count for the same Service Cedar "
            "decreased during incident X25.",
        ],
    )

    assert result["verdict"] == "supported"


def test_different_entity_not_contradiction():

    result = v6.resolve_new_proof(
        CLAIM,
        [
            FIRST,
            "The connection count belonging to Service Maple "
            "decreased during incident X25.",
        ],
    )

    assert result["verdict"] == "unsupported"


@pytest.mark.parametrize(
    "second",
    [
        "The connection count for the same Service Cedar "
        "decreased during incident X26.",

        "The error rate for the same Service Cedar "
        "decreased during incident X25.",

        "The connection count for the same Service Maple "
        "decreased during incident X25.",

        "The connection count for the same Service Cedar "
        "increased during incident X25.",

        "The connection count for Service Cedar "
        "decreased during incident X25.",
    ],
)
def test_ambiguous_compound_evidence(second):

    assert v6.resolve_new_proof(
        CLAIM, [FIRST, second]
    ) is None


def test_additional_evidence_not_ignored():

    assert v6.resolve_new_proof(
        CLAIM,
        [
            FIRST,
            "The connection count for the same Service Cedar "
            "decreased during incident X25.",
            "The monitoring reports conflict.",
        ],
    ) is None


def test_reordered_evidence():

    result = v6.resolve_new_proof(
        CLAIM,
        [
            "The connection count for the same Service Cedar "
            "decreased during incident X25.",
            FIRST,
        ],
    )

    assert result["verdict"] == "supported"
    assert result["evidence_ids"] == ["1", "2"]


def test_deterministic_path_does_not_call_model(monkeypatch):

    def forbidden(*args, **kwargs):
        pytest.fail("Model fallback must not be called.")

    monkeypatch.setattr(
        v6.v5,
        "evaluate_factual_claim",
        forbidden,
    )

    result = v6.evaluate_factual_claim(
        "The observed request latency exceeded 50 milliseconds.",
        [
            "The measured request latency was 70 milliseconds."
        ],
    )

    assert result["verdict"] == "supported"
    assert result["attempts"] == 0
    assert result["execution_path"] == "deterministic"


def test_v5_empty_evidence_preserved():

    result = v6.evaluate_factual_claim(
        "The service was restarted.",
        [],
    )

    assert result["verdict"] == "unsupported"
    assert result["attempts"] == 0


def test_unrecognized_input_uses_v5(monkeypatch):

    calls = []

    expected = {
        "verdict": "unsupported",
        "attempts": 1,
    }

    def fallback(claim, evidence, **kwargs):

        calls.append((claim, evidence))

        return expected

    monkeypatch.setattr(
        v6.v5,
        "evaluate_factual_claim",
        fallback,
    )

    result = v6.evaluate_factual_claim(
        "The database caused the outage.",
        ["The application was slow."],
    )

    assert result == expected
    assert len(calls) == 1
