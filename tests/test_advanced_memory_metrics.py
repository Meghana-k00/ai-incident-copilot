"""Behavioural tests for advanced memory retrieval metrics."""

import pytest

from evaluation.advanced_memory_metrics import (
    evaluate_memory_retrieval,
    summarize_memory_retrieval,
)


def test_perfect_retrieval():
    result = evaluate_memory_retrieval(
        ["M1", "M2"],
        ["M1", "M2"],
        k=2,
    )

    assert result["retrieved_precision"] == 1.0
    assert result["precision_at_k"] == 1.0
    assert result["recall_at_k"] == 1.0
    assert result["retrieved_f1"] == 1.0
    assert result["reciprocal_rank_at_k"] == 1.0
    assert result["false_positives"] == 0
    assert result["false_negatives"] == 0


def test_partial_retrieval():
    result = evaluate_memory_retrieval(
        ["M1", "M2"],
        ["M1", "M3"],
        k=2,
    )

    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["retrieved_precision"] == 0.5
    assert result["recall_at_k"] == 0.5
    assert result["retrieved_f1"] == 0.5


def test_fixed_cutoff_precision():
    result = evaluate_memory_retrieval(
        ["M1"],
        ["M1"],
        k=3,
    )

    assert result["retrieved_precision"] == 1.0
    assert result["precision_at_k"] == pytest.approx(1 / 3)
    assert result["recall_at_k"] == 1.0


@pytest.mark.parametrize(
    "retrieved,expected_rank",
    [
        (["M1", "X", "Y"], 1.0),
        (["X", "M1", "Y"], 0.5),
        (["X", "Y", "M1"], 1 / 3),
        (["X", "Y", "Z"], 0.0),
        ([], 0.0),
    ],
)
def test_reciprocal_rank(retrieved, expected_rank):
    result = evaluate_memory_retrieval(
        ["M1"],
        retrieved,
        k=3,
    )

    assert result["reciprocal_rank_at_k"] == pytest.approx(
        expected_rank
    )


def test_missing_relevant_memory():
    result = evaluate_memory_retrieval(
        ["M1"],
        [],
        k=3,
    )

    assert result["retrieved_precision"] is None
    assert result["recall_at_k"] == 0.0
    assert result["retrieved_f1"] == 0.0
    assert result["missing_relevant_ids"] == ["M1"]


def test_correct_negative_rejection():
    result = evaluate_memory_retrieval(
        [],
        [],
        k=3,
    )

    assert result["negative_case"] is True
    assert result["correct_negative_rejection"] is True
    assert result["recall_at_k"] is None
    assert result["retrieved_f1"] is None
    assert result["reciprocal_rank_at_k"] is None


def test_incorrect_negative_rejection():
    result = evaluate_memory_retrieval(
        [],
        ["M2"],
        k=3,
    )

    assert result["correct_negative_rejection"] is False
    assert result["false_positives"] == 1
    assert result["retrieved_precision"] == 0.0


def test_prohibited_memory_detection():
    result = evaluate_memory_retrieval(
        ["M1"],
        ["M2", "M1"],
        k=3,
        prohibited_ids=["M2"],
    )

    assert result["prohibited_memory_accepted"] is True
    assert result["prohibited_retrieved_ids"] == ["M2"]


@pytest.mark.parametrize(
    "identifier",
    ["STALE", "UNTRUSTED", "CONFLICTING", "IRRELEVANT"],
)
def test_excluded_fixture_detection(identifier):
    result = evaluate_memory_retrieval(
        [],
        [identifier],
        k=3,
        prohibited_ids=[identifier],
        candidate_ids=[identifier],
    )

    assert result["prohibited_memory_accepted"] is True
    assert result["unknown_memory_accepted"] is False


def test_unknown_memory_detection():
    result = evaluate_memory_retrieval(
        ["M1"],
        ["M1", "UNKNOWN"],
        k=3,
        candidate_ids=["M1", "M2"],
    )

    assert result["unknown_memory_accepted"] is True
    assert result["unknown_memory_ids"] == ["UNKNOWN"]


def test_unknown_memory_assessment_unavailable():
    result = evaluate_memory_retrieval(
        ["M1"],
        ["M1"],
        k=3,
    )

    assert result["unknown_memory_ids"] is None
    assert result["unknown_memory_accepted"] is None


def test_duplicate_retrieval_not_double_counted():
    result = evaluate_memory_retrieval(
        ["M1", "M2"],
        ["M1", "M1"],
        k=3,
    )

    assert result["duplicate_retrieval_count"] == 1
    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["recall_at_k"] == 0.5


def test_top_k_violation():
    result = evaluate_memory_retrieval(
        ["M1"],
        ["X", "Y", "M1"],
        k=2,
    )

    assert result["top_k_limit_respected"] is False
    assert result["total_retrieved_count"] == 3
    assert result["assessed_retrieved_count"] == 2
    assert result["true_positives"] == 0
    assert result["recall_at_k"] == 0.0


def test_prohibited_memory_beyond_cutoff_detected():
    result = evaluate_memory_retrieval(
        ["M1"],
        ["M1", "M2"],
        k=1,
        prohibited_ids=["M2"],
    )

    assert result["recall_at_k"] == 1.0
    assert result["prohibited_memory_accepted"] is True
    assert result["top_k_limit_respected"] is False


def test_unknown_memory_beyond_cutoff_detected():
    result = evaluate_memory_retrieval(
        ["M1"],
        ["M1", "UNKNOWN"],
        k=1,
        candidate_ids=["M1"],
    )

    assert result["unknown_memory_accepted"] is True


@pytest.mark.parametrize(
    "invalid",
    [0, -1, True, False, 1.5, "3", None],
)
def test_invalid_cutoff(invalid):
    with pytest.raises(ValueError):
        evaluate_memory_retrieval(
            ["M1"],
            [],
            k=invalid,
        )


@pytest.mark.parametrize(
    "invalid",
    [None, "", " ", " M1", "M1 ", 1, True, []],
)
def test_invalid_memory_identifier(invalid):
    with pytest.raises(ValueError):
        evaluate_memory_retrieval(
            [invalid],
            [],
            k=3,
        )


@pytest.mark.parametrize(
    "values",
    ["M1", None, 1, {}, {"M1"}],
)
def test_invalid_identifier_collection(values):
    with pytest.raises(ValueError):
        evaluate_memory_retrieval(
            values,
            [],
            k=3,
        )


def test_duplicate_reference_labels_rejected():
    with pytest.raises(ValueError):
        evaluate_memory_retrieval(
            ["M1", "M1"],
            [],
            k=3,
        )


def test_duplicate_candidate_labels_rejected():
    with pytest.raises(ValueError):
        evaluate_memory_retrieval(
            ["M1"],
            [],
            k=3,
            candidate_ids=["M1", "M1"],
        )


def test_duplicate_prohibited_labels_rejected():
    with pytest.raises(ValueError):
        evaluate_memory_retrieval(
            [],
            [],
            k=3,
            prohibited_ids=["M1", "M1"],
        )


def test_overlapping_reference_labels_rejected():
    with pytest.raises(ValueError):
        evaluate_memory_retrieval(
            ["M1"],
            [],
            k=3,
            prohibited_ids=["M1"],
        )


def test_missing_reference_fixture_rejected():
    with pytest.raises(ValueError):
        evaluate_memory_retrieval(
            ["M1"],
            [],
            k=3,
            candidate_ids=["M2"],
        )


def test_missing_prohibited_fixture_rejected():
    with pytest.raises(ValueError):
        evaluate_memory_retrieval(
            [],
            [],
            k=3,
            prohibited_ids=["M1"],
            candidate_ids=["M2"],
        )


def test_tuple_inputs_supported():
    result = evaluate_memory_retrieval(
        ("M1",),
        ("M1",),
        k=3,
    )

    assert result["retrieved_precision"] == 1.0


def test_original_inputs_unchanged():
    expected = ["M1"]
    retrieved = ["M2", "M1"]

    evaluate_memory_retrieval(
        expected,
        retrieved,
        k=3,
    )

    assert expected == ["M1"]
    assert retrieved == ["M2", "M1"]


def test_aggregate_metrics():

    results = [
        evaluate_memory_retrieval(
            ["M1", "M2"], ["M1", "X"], k=3
        ),
        evaluate_memory_retrieval(
            ["M3"], ["X", "M3"], k=3
        ),
        evaluate_memory_retrieval(
            [], [], k=3
        ),
        evaluate_memory_retrieval(
            [], ["X"], k=3,
            prohibited_ids=["X"],
        ),
    ]

    summary = summarize_memory_retrieval(results)

    assert summary["case_count"] == 4
    assert summary["true_positives"] == 2
    assert summary["false_positives"] == 3
    assert summary["false_negatives"] == 1
    assert summary["micro_precision"] == 0.4
    assert summary["micro_recall"] == pytest.approx(2 / 3)
    assert summary["micro_f1"] == 0.5
    assert summary["mrr_at_k"] == 0.75
    assert summary["negative_rejection_rate"] == 0.5
    assert summary["prohibited_memory_acceptance_cases"] == 1
    assert summary["semantic_usefulness_assessed"] is False


def test_empty_negative_cases_aggregate():
    summary = summarize_memory_retrieval([
        evaluate_memory_retrieval([], [], k=3),
        evaluate_memory_retrieval([], [], k=3),
    ])

    assert summary["micro_precision"] is None
    assert summary["micro_recall"] is None
    assert summary["micro_f1"] is None
    assert summary["mrr_at_k"] is None
    assert summary["negative_rejection_rate"] == 1.0


def test_unavailable_negative_metrics():
    summary = summarize_memory_retrieval([
        evaluate_memory_retrieval(
            ["M1"], ["M1"], k=3
        ),
    ])

    assert summary["negative_cases"] == 0
    assert summary["negative_rejection_rate"] is None
    assert summary["unknown_memory_acceptance_cases"] is None


def test_aggregate_unknown_memory_acceptance():
    summary = summarize_memory_retrieval([
        evaluate_memory_retrieval(
            [], ["UNKNOWN"], k=3,
            candidate_ids=["M1"],
        ),
    ])

    assert summary["unknown_memory_assessed_cases"] == 1
    assert summary["unknown_memory_acceptance_cases"] == 1


@pytest.mark.parametrize(
    "invalid",
    [[], None, {}, "results", [None]],
)
def test_invalid_aggregate_input(invalid):
    with pytest.raises(ValueError):
        summarize_memory_retrieval(invalid)


def test_no_semantic_usefulness_inferred():
    result = evaluate_memory_retrieval(
        ["M1"],
        ["M1"],
        k=3,
    )

    assert result["semantic_usefulness_assessed"] is False
