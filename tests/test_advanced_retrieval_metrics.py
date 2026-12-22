"""Behavioural tests for advanced retrieval evaluation metrics."""

import math

import pytest

from evaluation.advanced_retrieval_metrics import (
    evaluate_query,
    summarize_queries,
    percentile_latency,
    validate_k,
    validate_document_ids,
    validate_latency,
)


# ============================================================
# Metric correctness
# ============================================================


def test_perfect_retrieval():
    result = evaluate_query(
        ["A", "B"], ["A", "B"], k=2
    )

    for metric in (
        "precision_at_k",
        "recall_at_k",
        "f1_at_k",
        "reciprocal_rank_at_k",
        "hit_at_k",
        "ndcg_at_k",
    ):
        assert result[metric] == 1.0


def test_partial_retrieval():
    result = evaluate_query(
        ["A", "B"], ["A", "C"], k=2
    )

    assert result["precision_at_k"] == 0.5
    assert result["recall_at_k"] == 0.5
    assert result["f1_at_k"] == 0.5


def test_no_relevant_documents_retrieved():
    result = evaluate_query(
        ["A"], ["B", "C"], k=2
    )

    for metric in (
        "precision_at_k",
        "recall_at_k",
        "f1_at_k",
        "reciprocal_rank_at_k",
        "hit_at_k",
        "ndcg_at_k",
    ):
        assert result[metric] == 0


def test_empty_supported_retrieval():
    result = evaluate_query(["A"], [], k=3)

    assert result["supported"] is True
    assert result["recall_at_k"] == 0
    assert result["ndcg_at_k"] == 0
    assert result["unsupported_rejected"] is None


def test_precision_fixed_cutoff():
    result = evaluate_query(
        ["A"], ["A"], k=3
    )

    assert result["precision_at_k"] == pytest.approx(1 / 3)
    assert result["recall_at_k"] == 1.0


def test_cutoff_excludes_late_documents():
    result = evaluate_query(
        ["A"], ["B", "C", "A"], k=2
    )

    assert result["retrieved_document_ids"] == ["B", "C"]
    assert result["recall_at_k"] == 0
    assert result["hit_at_k"] == 0


def test_duplicate_retrieved_documents():
    result = evaluate_query(
        ["A", "B"], ["A", "A", "B"], k=2
    )

    assert result["duplicate_count"] == 1
    assert result["raw_retrieved_count"] == 3
    assert result["retrieved_count"] == 2
    assert result["matched_count"] == 2
    assert result["precision_at_k"] == 1.0


def test_duplicate_expected_documents():
    result = evaluate_query(
        ["A", "A", "B"], ["A"], k=2
    )

    assert result["expected_count"] == 2
    assert result["recall_at_k"] == 0.5


def test_document_identity_is_preserved():
    result = evaluate_query(
        ["A"], ["a"], k=1
    )

    assert result["matched_count"] == 0
    assert result["missing_document_ids"] == ["A"]


def test_missing_and_irrelevant_documents():
    result = evaluate_query(
        ["A", "B"], ["C", "A"], k=2
    )

    assert result["matched_document_ids"] == ["A"]
    assert result["missing_document_ids"] == ["B"]
    assert result["irrelevant_document_ids"] == ["C"]


# ============================================================
# Ranking quality
# ============================================================


@pytest.mark.parametrize(
    "retrieved, expected_rank",
    [
        (["A", "B", "C"], 1.0),
        (["B", "A", "C"], 0.5),
        (["B", "C", "A"], 1 / 3),
        (["B", "C", "D"], 0.0),
    ],
)
def test_reciprocal_rank(retrieved, expected_rank):
    result = evaluate_query(
        ["A"], retrieved, k=3
    )

    assert result["reciprocal_rank_at_k"] == pytest.approx(
        expected_rank
    )


def test_ndcg_exact_ranking_calculation():
    result = evaluate_query(
        ["A", "B"], ["C", "A", "B"], k=3
    )

    expected = (
        1 / math.log2(3)
        + 1 / math.log2(4)
    ) / (
        1 + 1 / math.log2(3)
    )

    assert result["ndcg_at_k"] == pytest.approx(expected)


def test_ndcg_rewards_earlier_relevance():
    early = evaluate_query(
        ["A", "B"], ["A", "B", "C"], k=3
    )

    late = evaluate_query(
        ["A", "B"], ["C", "A", "B"], k=3
    )

    assert early["recall_at_k"] == late["recall_at_k"]
    assert early["ndcg_at_k"] > late["ndcg_at_k"]


def test_ndcg_ideal_ranking_respects_cutoff():
    result = evaluate_query(
        ["A", "B", "C"], ["A", "B"], k=2
    )

    assert result["ndcg_at_k"] == 1.0
    assert result["recall_at_k"] == pytest.approx(2 / 3)


# ============================================================
# Unsupported queries
# ============================================================


def test_unsupported_query_rejected():
    result = evaluate_query([], [], k=3)

    assert result["supported"] is False
    assert result["unsupported_rejected"] is True


def test_unsupported_query_accepted():
    result = evaluate_query([], ["A"], k=3)

    assert result["unsupported_rejected"] is False
    assert result["irrelevant_document_ids"] == ["A"]


def test_unsupported_ranking_metrics_not_applicable():
    result = evaluate_query([], [], k=3)

    for metric in (
        "precision_at_k",
        "recall_at_k",
        "f1_at_k",
        "reciprocal_rank_at_k",
        "hit_at_k",
        "ndcg_at_k",
    ):
        assert result[metric] is None


# ============================================================
# Aggregation
# ============================================================


def test_mixed_query_aggregation():
    results = [
        evaluate_query(["A"], ["A"], k=3),
        evaluate_query(["B", "C"], ["B"], k=3),
        evaluate_query([], [], k=3),
        evaluate_query([], ["D"], k=3),
    ]

    summary = summarize_queries(
        results, [10, 20, 30, 40]
    )

    assert summary["query_count"] == 4
    assert summary["supported_query_count"] == 2
    assert summary["unsupported_query_count"] == 2

    assert summary["macro_precision_at_k"] == pytest.approx(1 / 3)
    assert summary["macro_recall_at_k"] == 0.75
    assert summary["micro_precision"] == pytest.approx(2 / 3)
    assert summary["micro_recall"] == pytest.approx(2 / 3)
    assert summary["micro_f1"] == pytest.approx(2 / 3)

    assert summary["hit_rate_at_k"] == 1.0
    assert summary["unsupported_rejection_rate"] == 0.5

    assert summary["matched_documents"] == 2
    assert summary["expected_documents"] == 3
    assert summary["retrieved_documents"] == 3

    assert summary["average_latency_ms"] == 25
    assert summary["p95_latency_ms"] == 40


def test_macro_and_micro_recall_are_distinct():
    results = [
        evaluate_query(["A"], ["A"], k=3),
        evaluate_query(["B", "C", "D"], ["B"], k=3),
    ]

    summary = summarize_queries(results)

    assert summary["macro_recall_at_k"] == pytest.approx(2 / 3)
    assert summary["micro_recall"] == 0.5


def test_all_unsupported_queries():
    summary = summarize_queries([
        evaluate_query([], [], k=3)
    ])

    assert summary["macro_recall_at_k"] is None
    assert summary["mean_ndcg_at_k"] is None
    assert summary["micro_recall"] is None
    assert summary["micro_f1"] is None
    assert summary["unsupported_rejection_rate"] == 1.0


def test_all_supported_queries():
    summary = summarize_queries([
        evaluate_query(["A"], ["A"], k=3)
    ])

    assert summary["unsupported_rejection_rate"] is None
    assert summary["macro_recall_at_k"] == 1.0


def test_all_supported_queries_return_empty():
    summary = summarize_queries([
        evaluate_query(["A"], [], k=3)
    ])

    assert summary["micro_precision"] is None
    assert summary["micro_recall"] == 0.0
    assert summary["micro_f1"] == 0.0


def test_missing_latency_measurements():
    summary = summarize_queries([
        evaluate_query(["A"], ["A"], k=3)
    ])

    assert summary["latency_sample_count"] == 0
    assert summary["average_latency_ms"] is None
    assert summary["p95_latency_ms"] is None


def test_duplicate_counts_aggregated():
    summary = summarize_queries([
        evaluate_query(["A"], ["A", "A"], k=3),
        evaluate_query(["B"], ["B", "B"], k=3),
    ])

    assert summary["duplicate_documents"] == 2


def test_empty_aggregation_rejected():
    with pytest.raises(ValueError):
        summarize_queries([])


def test_mixed_cutoffs_rejected():
    with pytest.raises(ValueError):
        summarize_queries([
            evaluate_query(["A"], ["A"], k=1),
            evaluate_query(["B"], ["B"], k=2),
        ])


def test_latency_count_mismatch_rejected():
    with pytest.raises(ValueError):
        summarize_queries(
            [evaluate_query(["A"], ["A"])],
            [10, 20],
        )


# ============================================================
# Latency metrics
# ============================================================


@pytest.mark.parametrize(
    "values, percentile, expected",
    [
        ([10, 20, 30, 40], 95, 40),
        (list(range(1, 101)), 95, 95),
        ([30, 10, 20], 50, 20),
        ([15], 95, 15),
        ([10, 20, 30], 100, 30),
        ([], 95, None),
    ],
)
def test_latency_percentiles(values, percentile, expected):
    assert percentile_latency(
        values, percentile
    ) == expected


# ============================================================
# Input validation
# ============================================================


@pytest.mark.parametrize(
    "value",
    [0, -1, True, False, 1.5, "3", None],
)
def test_invalid_cutoffs(value):
    with pytest.raises(ValueError):
        validate_k(value)


@pytest.mark.parametrize(
    "value",
    ["A", None, {"A"}, [""], ["   "], [123], [None]],
)
def test_invalid_document_identifiers(value):
    with pytest.raises(ValueError):
        validate_document_ids(value)


@pytest.mark.parametrize(
    "value",
    [-1, True, "10", None, float("nan"),
     float("inf"), float("-inf")],
)
def test_invalid_latency_values(value):
    with pytest.raises(ValueError):
        validate_latency(value)


@pytest.mark.parametrize(
    "value",
    [0, -1, 101, True, "95", None, float("nan")],
)
def test_invalid_percentiles(value):
    with pytest.raises(ValueError):
        percentile_latency([10, 20], value)


def test_valid_input_types():
    assert validate_k(3) == 3
    assert validate_document_ids(("A", "B")) == ["A", "B"]
    assert validate_latency(0) == 0.0


def test_evaluation_does_not_mutate_inputs():
    expected = ["A", "B"]
    retrieved = ["A", "A", "C", "B"]

    evaluate_query(expected, retrieved, k=2)

    assert expected == ["A", "B"]
    assert retrieved == ["A", "A", "C", "B"]
