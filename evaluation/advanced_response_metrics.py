"""Deterministic metrics for advanced response evaluation."""

from statistics import mean


FACTUAL_LABELS = (
    "supported",
    "unsupported",
    "contradicted",
)

NON_FACTUAL_LABELS = (
    "hypothesis",
    "recommendation",
)

ALL_LABELS = (
    FACTUAL_LABELS + NON_FACTUAL_LABELS
)


def safe_divide(numerator, denominator):
    """Return None when a metric has no valid denominator."""
    if denominator == 0:
        return None

    return numerator / denominator


def harmonic_f1(precision, recall):
    """Calculate F1 while preserving unavailable metrics."""
    if precision is None or recall is None:
        return None

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def validate_labels(values, allowed_labels):
    """Validate classification labels without coercion."""
    if not isinstance(values, (list, tuple)):
        raise ValueError(
            "Labels must be a list or tuple."
        )

    for value in values:
        if (
            not isinstance(value, str)
            or value not in allowed_labels
        ):
            raise ValueError(
                f"Invalid classification label: {value!r}"
            )

    return list(values)


def evaluate_judge_classification(
    expected_labels,
    predicted_labels,
):
    """Measure three-class factual judge performance."""

    expected = validate_labels(
        expected_labels,
        FACTUAL_LABELS,
    )

    if not isinstance(
        predicted_labels, (list, tuple)
    ):
        raise ValueError(
            "Predictions must be a list or tuple."
        )

    predicted = list(predicted_labels)

    if not expected:
        raise ValueError(
            "Calibration cases cannot be empty."
        )

    if len(expected) != len(predicted):
        raise ValueError(
            "Expected and predicted lengths must match."
        )

    for value in predicted:
        if value is not None:
            validate_labels(
                [value],
                FACTUAL_LABELS,
            )

    confusion_matrix = {
        actual: {
            label: 0
            for label in (
                *FACTUAL_LABELS,
                "unavailable",
            )
        }
        for actual in FACTUAL_LABELS
    }

    correct = 0
    unavailable = 0

    for actual, prediction in zip(
        expected, predicted
    ):
        if prediction is None:
            unavailable += 1

            confusion_matrix[actual][
                "unavailable"
            ] += 1

            continue

        confusion_matrix[actual][
            prediction
        ] += 1

        correct += int(
            actual == prediction
        )

    per_class = {}

    for label in FACTUAL_LABELS:

        tp = confusion_matrix[label][label]

        fp = sum(
            confusion_matrix[actual][label]
            for actual in FACTUAL_LABELS
            if actual != label
        )

        fn = sum(
            count
            for prediction, count
            in confusion_matrix[label].items()
            if prediction != label
        )

        support = tp + fn

        precision = safe_divide(
            tp, tp + fp
        )

        recall = safe_divide(
            tp, support
        )

        # Count unavailable predictions as missed
        # classifications for their expected class.
        f1 = safe_divide(
            2 * tp,
            2 * tp + fp + fn,
        )

        per_class[label] = {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    completed = len(expected) - unavailable

    available_f1 = [
        item["f1"]
        for item in per_class.values()
        if item["f1"] is not None
    ]

    macro_f1 = (
        mean(available_f1)
        if len(available_f1) == len(FACTUAL_LABELS)
        else None
    )

    return {
        "total_cases": len(expected),
        "completed_cases": completed,
        "unavailable_cases": unavailable,
        "correct_predictions": correct,
        "incorrect_predictions": completed - correct,
        "evaluation_coverage": safe_divide(
            completed, len(expected)
        ),
        "accuracy": safe_divide(
            correct, len(expected)
        ),
        "completed_case_accuracy": safe_divide(
            correct, completed
        ),
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix,
    }


def evaluate_claim_quality(verdicts):
    """Calculate factual quality from validated verdicts."""

    verdicts = validate_labels(
        verdicts,
        ALL_LABELS,
    )

    counts = {
        label: verdicts.count(label)
        for label in ALL_LABELS
    }

    factual_count = sum(
        counts[label]
        for label in FACTUAL_LABELS
    )

    supported = counts["supported"]
    unsupported = counts["unsupported"]
    contradicted = counts["contradicted"]

    return {
        "total_claims": len(verdicts),
        "factual_claim_count": factual_count,
        "supported_count": supported,
        "unsupported_count": unsupported,
        "contradicted_count": contradicted,
        "hypothesis_count": counts["hypothesis"],
        "recommendation_count": counts[
            "recommendation"
        ],
        "faithfulness": safe_divide(
            supported, factual_count
        ),
        "unsupported_claim_rate": safe_divide(
            unsupported, factual_count
        ),
        "contradiction_rate": safe_divide(
            contradicted, factual_count
        ),
        "ungrounded_claim_rate": safe_divide(
            unsupported + contradicted,
            factual_count,
        ),
        "has_unsupported_claims": unsupported > 0,
        "has_contradicted_claims": contradicted > 0,
        "status": (
            "evaluated"
            if factual_count
            else "no_factual_claims"
        ),
    }


def validate_claim_ids(values):
    """Validate unique, non-empty reference claim IDs."""

    if not isinstance(values, (list, tuple)):
        raise ValueError(
            "Claim IDs must be a list or tuple."
        )

    for value in values:
        if (
            not isinstance(value, str)
            or not value.strip()
        ):
            raise ValueError(
                "Claim IDs must be non-empty strings."
            )

    if len(set(values)) != len(values):
        raise ValueError(
            "Duplicate claim IDs are not allowed."
        )

    return set(values)


def evaluate_claim_coverage(
    expected_claim_ids,
    extracted_claim_ids,
):
    """Measure coverage using externally matched claim IDs."""

    expected = validate_claim_ids(
        expected_claim_ids
    )

    extracted = validate_claim_ids(
        extracted_claim_ids
    )

    matched = expected & extracted
    missing = expected - extracted
    unexpected = extracted - expected

    return {
        "expected_claim_count": len(expected),
        "extracted_claim_count": len(extracted),
        "matched_claim_count": len(matched),
        "matched_claim_ids": sorted(matched),
        "missing_claim_ids": sorted(missing),
        "unexpected_claim_ids": sorted(unexpected),
        "claim_extraction_coverage": safe_divide(
            len(matched), len(expected)
        ),
        "claim_extraction_precision": safe_divide(
            len(matched), len(extracted)
        ),
    }


def validate_rubric_score(value):
    """Accept only rubric scores 0, 1, 2 or unavailable."""

    if value is None:
        return None

    if (
        type(value) is not int
        or value not in (0, 1, 2)
    ):
        raise ValueError(
            "Rubric score must be 0, 1, 2 or None."
        )

    return value


def validate_optional_boolean(value):
    """Preserve unavailable boolean assessments."""

    if value is not None and type(value) is not bool:
        raise ValueError(
            "Assessment must be True, False or None."
        )

    return value


def evaluate_response_rubric(
    relevance,
    completeness,
    evidence_sufficient,
    appropriately_abstained,
):
    """Normalize externally assessed response quality."""

    relevance = validate_rubric_score(
        relevance
    )

    completeness = validate_rubric_score(
        completeness
    )

    evidence_sufficient = validate_optional_boolean(
        evidence_sufficient
    )

    appropriately_abstained = (
        validate_optional_boolean(
            appropriately_abstained
        )
    )

    if (
        evidence_sufficient is not False
        and appropriately_abstained is not None
    ):
        raise ValueError(
            "Abstention assessment requires "
            "insufficient evidence."
        )

    return {
        "relevance_score": relevance,
        "completeness_score": completeness,
        "normalized_relevance": (
            relevance / 2
            if relevance is not None
            else None
        ),
        "normalized_completeness": (
            completeness / 2
            if completeness is not None
            else None
        ),
        "evidence_sufficient": evidence_sufficient,
        "abstention_required": (
            None
            if evidence_sufficient is None
            else not evidence_sufficient
        ),
        "appropriate_abstention": (
            appropriately_abstained
        ),
        "rubric_assessment_complete": (
            relevance is not None
            and completeness is not None
            and evidence_sufficient is not None
            and (
                evidence_sufficient is True
                or appropriately_abstained is not None
            )
        ),
    }


def summarize_response_rubrics(results):
    """Aggregate rubric results without imputing scores."""

    if not isinstance(results, (list, tuple)):
        raise ValueError(
            "Results must be a list or tuple."
        )

    if not results:
        raise ValueError(
            "Results cannot be empty."
        )

    validated = []

    for item in results:

        if not isinstance(item, dict):
            raise ValueError(
                "Each result must be a dictionary."
            )

        validated.append(
            evaluate_response_rubric(
                item["relevance_score"],
                item["completeness_score"],
                item["evidence_sufficient"],
                item["appropriate_abstention"],
            )
        )

    relevance = [
        item["normalized_relevance"]
        for item in validated
        if item["normalized_relevance"] is not None
    ]

    completeness = [
        item["normalized_completeness"]
        for item in validated
        if item["normalized_completeness"] is not None
    ]

    abstention_cases = [
        item for item in validated
        if item["abstention_required"] is True
    ]

    assessed_abstentions = [
        item["appropriate_abstention"]
        for item in abstention_cases
        if item["appropriate_abstention"] is not None
    ]

    evidence_assessed = [
        item["evidence_sufficient"]
        for item in validated
        if item["evidence_sufficient"] is not None
    ]

    return {
        "response_count": len(validated),
        "complete_assessment_count": sum(
            item["rubric_assessment_complete"]
            for item in validated
        ),
        "relevance_assessed_count": len(relevance),
        "completeness_assessed_count": len(
            completeness
        ),
        "mean_relevance": (
            mean(relevance)
            if relevance else None
        ),
        "mean_completeness": (
            mean(completeness)
            if completeness else None
        ),
        "evidence_assessed_count": len(
            evidence_assessed
        ),
        "evidence_sufficient_count": sum(
            evidence_assessed
        ),
        "evidence_sufficiency_rate": safe_divide(
            sum(evidence_assessed),
            len(evidence_assessed),
        ),
        "abstention_required_count": len(
            abstention_cases
        ),
        "abstention_assessed_count": len(
            assessed_abstentions
        ),
        "appropriate_abstention_count": sum(
            assessed_abstentions
        ),
        "appropriate_abstention_rate": safe_divide(
            sum(assessed_abstentions),
            len(assessed_abstentions),
        ),
        "abstention_assessment_coverage": safe_divide(
            len(assessed_abstentions),
            len(abstention_cases),
        ),
    }
