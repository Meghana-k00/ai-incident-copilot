"""Deterministic evaluation of historical memory retrieval."""

from collections import Counter


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _validate_ids(values, *, unique=False):

    if not isinstance(values, (list, tuple)):
        raise ValueError("Memory identifiers must be a list or tuple.")

    result = list(values)

    if any(
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        for value in result
    ):
        raise ValueError("Invalid memory identifier.")

    if unique and len(result) != len(set(result)):
        raise ValueError("Duplicate reference memory identifier.")

    return result


def evaluate_memory_retrieval(
    expected_relevant_ids,
    retrieved_ids,
    *,
    k,
    prohibited_ids=(),
    candidate_ids=None,
):
    """Evaluate memory identities without asserting semantic usefulness.

    Memory identifiers are stable evaluation fixture labels.
    SQLite record identifiers must be mapped to these labels
    before evaluation.
    """

    if type(k) is not int or k <= 0:
        raise ValueError("K must be a positive integer.")

    expected = set(
        _validate_ids(
            expected_relevant_ids,
            unique=True,
        )
    )

    retrieved = _validate_ids(retrieved_ids)

    prohibited = set(
        _validate_ids(
            prohibited_ids,
            unique=True,
        )
    )

    if expected & prohibited:
        raise ValueError("Relevant and prohibited labels overlap.")

    candidates = None

    if candidate_ids is not None:

        candidates = set(
            _validate_ids(
                candidate_ids,
                unique=True,
            )
        )

        if not (expected | prohibited).issubset(candidates):
            raise ValueError("Reference memory is absent from fixtures.")

    ranked = retrieved[:k]
    matched = set(ranked) & expected

    true_positives = len(matched)
    false_positives = len(ranked) - true_positives
    false_negatives = len(expected - matched)

    precision = _rate(
        true_positives,
        len(ranked),
    )

    recall = _rate(
        true_positives,
        len(expected),
    )

    if not expected:
        f1 = None
    elif true_positives == 0:
        f1 = 0.0
    else:
        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    first_relevant_rank = next(
        (
            rank
            for rank, identifier in enumerate(ranked, 1)
            if identifier in expected
        ),
        None,
    )

    reciprocal_rank = (
        None if not expected
        else (
            1 / first_relevant_rank
            if first_relevant_rank is not None
            else 0.0
        )
    )

    duplicates = Counter(retrieved)

    prohibited_matches = sorted(
        set(retrieved) & prohibited
    )

    unknown = (
        None if candidates is None
        else sorted(set(retrieved) - candidates)
    )

    return {
        "k": k,
        "expected_relevant_count": len(expected),
        "total_retrieved_count": len(retrieved),
        "assessed_retrieved_count": len(ranked),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "retrieved_precision": precision,
        "precision_at_k": true_positives / k,
        "recall_at_k": recall,
        "retrieved_f1": f1,
        "reciprocal_rank_at_k": reciprocal_rank,
        "matched_relevant_ids": sorted(matched),
        "missing_relevant_ids": sorted(expected - matched),
        "unexpected_memory_ids": sorted(set(retrieved) - expected),
        "prohibited_retrieved_ids": prohibited_matches,
        "prohibited_memory_accepted": bool(prohibited_matches),
        "unknown_memory_ids": unknown,
        "unknown_memory_accepted": (
            None if unknown is None else bool(unknown)
        ),
        "negative_case": not expected,
        "correct_negative_rejection": (
            not retrieved if not expected else None
        ),
        "duplicate_retrieval_count": sum(
            count - 1 for count in duplicates.values()
        ),
        "top_k_limit_respected": len(retrieved) <= k,
        "semantic_usefulness_assessed": False,
    }


def summarize_memory_retrieval(results):
    """Aggregate measured retrieval results without imputing scores."""

    if not isinstance(results, (list, tuple)) or not results:
        raise ValueError("Nonempty retrieval results required.")

    if any(not isinstance(item, dict) for item in results):
        raise ValueError("Each result must be a dictionary.")

    tp = sum(item["true_positives"] for item in results)
    fp = sum(item["false_positives"] for item in results)
    fn = sum(item["false_negatives"] for item in results)

    precision = _rate(tp, tp + fp)
    recall = _rate(tp, tp + fn)

    record_reciprocal_ranks = [
        item["reciprocal_rank_at_k"]
        for item in results
        if item["reciprocal_rank_at_k"] is not None
    ]

    negative_cases = [
        item for item in results
        if item["negative_case"]
    ]

    correctly_rejected = sum(
        item["correct_negative_rejection"] is True
        for item in negative_cases
    )

    known_fixture_cases = [
        item for item in results
        if item["unknown_memory_accepted"] is not None
    ]

    return {
        "case_count": len(results),
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": _rate(
            2 * tp,
            2 * tp + fp + fn,
        ),
        "mrr_at_k": _rate(
            sum(record_reciprocal_ranks),
            len(record_reciprocal_ranks),
        ),
        "supported_cases": len(record_reciprocal_ranks),
        "negative_cases": len(negative_cases),
        "correct_negative_rejections": correctly_rejected,
        "negative_rejection_rate": _rate(
            correctly_rejected,
            len(negative_cases),
        ),
        "prohibited_memory_acceptance_cases": sum(
            item["prohibited_memory_accepted"]
            for item in results
        ),
        "unknown_memory_assessed_cases": len(known_fixture_cases),
        "unknown_memory_acceptance_cases": (
            sum(
                item["unknown_memory_accepted"]
                for item in known_fixture_cases
            )
            if known_fixture_cases else None
        ),
        "top_k_violation_cases": sum(
            not item["top_k_limit_respected"]
            for item in results
        ),
        "duplicate_retrievals": sum(
            item["duplicate_retrieval_count"]
            for item in results
        ),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "semantic_usefulness_assessed": False,
    }
