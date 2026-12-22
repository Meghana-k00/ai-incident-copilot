"""Deterministic metrics for advanced retrieval evaluation."""

from math import ceil, isfinite, log2
from statistics import mean


def validate_k(k):
    """Validate the requested retrieval cutoff."""

    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or k < 1
    ):
        raise ValueError("k must be a positive integer.")

    return k


def validate_document_ids(values):
    """Validate document identifiers without changing their identity."""

    if not isinstance(values, (list, tuple)):
        raise ValueError("Document identifiers must be a list or tuple.")

    if any(
        not isinstance(value, str)
        or not value.strip()
        for value in values
    ):
        raise ValueError("Document identifiers must be non-empty strings.")

    return list(values)


def validate_latency(value):
    """Reject invalid or non-finite latency measurements."""

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError("Latency must be finite and non-negative.")

    return float(value)


def evaluate_query(expected_ids, retrieved_ids, k=3):
    """Calculate cutoff-aware binary relevance metrics."""

    validate_k(k)

    expected = set(
        validate_document_ids(expected_ids)
    )

    raw_retrieved = validate_document_ids(retrieved_ids)

    unique_retrieved = list(
        dict.fromkeys(raw_retrieved)
    )

    ranked = unique_retrieved[:k]

    matched = expected.intersection(ranked)

    result = {
        "k": k,
        "supported": bool(expected),
        "expected_document_ids": sorted(expected),
        "retrieved_document_ids": ranked,
        "matched_document_ids": sorted(matched),
        "missing_document_ids": sorted(expected - matched),
        "irrelevant_document_ids": [
            item for item in ranked
            if item not in expected
        ],
        "expected_count": len(expected),
        "retrieved_count": len(ranked),
        "matched_count": len(matched),
        "raw_retrieved_count": len(raw_retrieved),
        "duplicate_count": (
            len(raw_retrieved) - len(unique_retrieved)
        ),
        "precision_at_k": None,
        "recall_at_k": None,
        "f1_at_k": None,
        "reciprocal_rank_at_k": None,
        "hit_at_k": None,
        "ndcg_at_k": None,
        "unsupported_rejected": None,
    }

    if not expected:
        result["unsupported_rejected"] = not raw_retrieved
        return result

    precision = len(matched) / k
    recall = len(matched) / len(expected)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    reciprocal_rank = next(
        (
            1 / rank
            for rank, item in enumerate(ranked, start=1)
            if item in expected
        ),
        0.0,
    )

    dcg = sum(
        1 / log2(rank + 1)
        for rank, item in enumerate(ranked, start=1)
        if item in expected
    )

    ideal_dcg = sum(
        1 / log2(rank + 1)
        for rank in range(
            1, min(k, len(expected)) + 1
        )
    )

    result.update({
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_at_k": f1,
        "reciprocal_rank_at_k": reciprocal_rank,
        "hit_at_k": int(bool(matched)),
        "ndcg_at_k": dcg / ideal_dcg,
    })

    return result


def percentile_latency(values, percentile=95):
    """Calculate a nearest-rank latency percentile."""

    if (
        isinstance(percentile, bool)
        or not isinstance(percentile, (int, float))
        or not isfinite(percentile)
        or not 0 < percentile <= 100
    ):
        raise ValueError("Percentile must be in (0, 100].")

    ordered = sorted(
        validate_latency(value)
        for value in values
    )

    if not ordered:
        return None

    index = ceil(
        percentile / 100 * len(ordered)
    ) - 1

    return ordered[index]


def summarize_queries(results, latencies_ms=None):
    """Aggregate per-query metrics without hiding missing coverage."""

    results = list(results)

    if not results:
        raise ValueError("At least one query result is required.")

    cutoffs = {
        result["k"] for result in results
    }

    if len(cutoffs) != 1:
        raise ValueError("All query results must use the same cutoff.")

    supported = [
        result for result in results
        if result["supported"]
    ]

    unsupported = [
        result for result in results
        if not result["supported"]
    ]

    def average_metric(name):
        return (
            mean(result[name] for result in supported)
            if supported
            else None
        )

    total_matched = sum(
        result["matched_count"] for result in results
    )

    total_expected = sum(
        result["expected_count"] for result in results
    )

    total_retrieved = sum(
        result["retrieved_count"] for result in results
    )

    micro_precision = (
        total_matched / total_retrieved
        if total_retrieved
        else None
    )

    micro_recall = (
        total_matched / total_expected
        if total_expected
        else None
    )

    micro_f1 = None

    if total_expected:
        precision = micro_precision or 0.0
        recall = micro_recall or 0.0

        micro_f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

    latencies = (
        []
        if latencies_ms is None
        else [
            validate_latency(value)
            for value in latencies_ms
        ]
    )

    if latencies_ms is not None and len(latencies) != len(results):
        raise ValueError("Latency count must match query count.")

    return {
        "k": next(iter(cutoffs)),
        "query_count": len(results),
        "supported_query_count": len(supported),
        "unsupported_query_count": len(unsupported),
        "macro_precision_at_k": average_metric("precision_at_k"),
        "macro_recall_at_k": average_metric("recall_at_k"),
        "macro_f1_at_k": average_metric("f1_at_k"),
        "mrr_at_k": average_metric("reciprocal_rank_at_k"),
        "hit_rate_at_k": average_metric("hit_at_k"),
        "mean_ndcg_at_k": average_metric("ndcg_at_k"),
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "matched_documents": total_matched,
        "expected_documents": total_expected,
        "retrieved_documents": total_retrieved,
        "unsupported_rejection_rate": (
            mean(
                int(result["unsupported_rejected"])
                for result in unsupported
            )
            if unsupported
            else None
        ),
        "latency_sample_count": len(latencies),
        "average_latency_ms": (
            mean(latencies) if latencies else None
        ),
        "p95_latency_ms": percentile_latency(latencies, 95),
        "duplicate_documents": sum(
            result["duplicate_count"] for result in results
        ),
    }
