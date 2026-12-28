"""Behavioural tests for advanced response quality metrics."""

import pytest

from evaluation.advanced_response_metrics import (
    safe_divide,
    harmonic_f1,
    validate_labels,
    validate_claim_ids,
    validate_rubric_score,
    validate_optional_boolean,
    evaluate_judge_classification,
    evaluate_claim_quality,
    evaluate_claim_coverage,
    evaluate_response_rubric,
    summarize_response_rubrics,
)


LABELS = [
    "supported",
    "unsupported",
    "contradicted",
]


# 1. Mathematical helper tests.

@pytest.mark.parametrize(
    "numerator,denominator,expected",
    [
        (1, 2, 0.5),
        (0, 4, 0.0),
        (3, 3, 1.0),
        (0, 0, None),
    ],
)
def test_safe_divide(
    numerator, denominator, expected
):
    assert safe_divide(
        numerator, denominator
    ) == expected


@pytest.mark.parametrize(
    "precision,recall,expected",
    [
        (1.0, 1.0, 1.0),
        (0.5, 1.0, 2 / 3),
        (0.0, 0.0, 0.0),
        (None, 1.0, None),
        (1.0, None, None),
    ],
)
def test_harmonic_f1(
    precision, recall, expected
):
    actual = harmonic_f1(
        precision, recall
    )

    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


# 2. Classification accuracy and confusion matrix.

def test_perfect_judge():
    result = evaluate_judge_classification(
        LABELS, LABELS
    )

    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["evaluation_coverage"] == 1.0
    assert result["correct_predictions"] == 3
    assert result["incorrect_predictions"] == 0
    assert result["unavailable_cases"] == 0


def test_all_predictions_wrong():
    result = evaluate_judge_classification(
        LABELS,
        [
            "unsupported",
            "contradicted",
            "supported",
        ],
    )

    assert result["accuracy"] == 0.0
    assert result["macro_f1"] == 0.0
    assert result["incorrect_predictions"] == 3


def test_confusion_matrix_orientation():
    result = evaluate_judge_classification(
        LABELS,
        [
            "unsupported",
            "unsupported",
            "contradicted",
        ],
    )

    matrix = result["confusion_matrix"]

    assert matrix["supported"]["unsupported"] == 1
    assert matrix["unsupported"]["unsupported"] == 1
    assert matrix["contradicted"]["contradicted"] == 1
    assert matrix["unsupported"]["supported"] == 0


def test_per_class_metrics():
    result = evaluate_judge_classification(
        [
            "supported",
            "supported",
            "unsupported",
            "unsupported",
            "contradicted",
            "contradicted",
        ],
        [
            "supported",
            "unsupported",
            "unsupported",
            "unsupported",
            "contradicted",
            "supported",
        ],
    )

    supported = result["per_class"]["supported"]

    assert supported["true_positive"] == 1
    assert supported["false_positive"] == 1
    assert supported["false_negative"] == 1
    assert supported["support"] == 2
    assert supported["precision"] == 0.5
    assert supported["recall"] == 0.5
    assert supported["f1"] == 0.5

    assert result["accuracy"] == pytest.approx(
        4 / 6
    )

    assert result["macro_f1"] == pytest.approx(
        (0.5 + 0.8 + 2 / 3) / 3
    )


def test_class_never_predicted():
    result = evaluate_judge_classification(
        LABELS,
        ["supported"] * 3,
    )

    contradicted = result["per_class"][
        "contradicted"
    ]

    assert contradicted["precision"] is None
    assert contradicted["recall"] == 0.0
    assert contradicted["f1"] == 0.0


def test_absent_class_macro_f1_unavailable():
    result = evaluate_judge_classification(
        ["supported"],
        ["supported"],
    )

    assert result["accuracy"] == 1.0
    assert result["macro_f1"] is None


def test_unavailable_prediction():
    result = evaluate_judge_classification(
        LABELS,
        ["supported", None, "contradicted"],
    )

    assert result["total_cases"] == 3
    assert result["completed_cases"] == 2
    assert result["unavailable_cases"] == 1
    assert result["incorrect_predictions"] == 0
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["completed_case_accuracy"] == 1.0
    assert result["evaluation_coverage"] == pytest.approx(2 / 3)
    assert result["macro_f1"] == pytest.approx(2 / 3)


def test_unavailable_prediction_counts_as_missed_class():
    result = evaluate_judge_classification(
        LABELS,
        ["supported", None, "contradicted"],
    )

    unsupported = result["per_class"][
        "unsupported"
    ]

    assert unsupported["false_negative"] == 1
    assert unsupported["recall"] == 0.0
    assert unsupported["f1"] == 0.0

    assert result["confusion_matrix"][
        "unsupported"
    ]["unavailable"] == 1


def test_all_predictions_unavailable():
    result = evaluate_judge_classification(
        LABELS,
        [None, None, None],
    )

    assert result["accuracy"] == 0.0
    assert result["completed_case_accuracy"] is None
    assert result["evaluation_coverage"] == 0.0
    assert result["unavailable_cases"] == 3
    assert result["incorrect_predictions"] == 0
    assert result["macro_f1"] == 0.0


@pytest.mark.parametrize(
    "expected,predicted",
    [
        ([], []),
        (LABELS, ["supported"]),
        (["invalid"], ["supported"]),
        (["supported"], ["invalid"]),
        (["supported"], [True]),
        (["supported"], "supported"),
        (["supported"], None),
        ([None], [None]),
        (["hypothesis"], ["supported"]),
    ],
)
def test_invalid_classification_inputs(
    expected, predicted
):
    with pytest.raises(ValueError):
        evaluate_judge_classification(
            expected, predicted
        )


# 3. Claim-level factual quality.

def test_all_claims_supported():
    result = evaluate_claim_quality(
        ["supported"] * 3
    )

    assert result["faithfulness"] == 1.0
    assert result["unsupported_claim_rate"] == 0.0
    assert result["contradiction_rate"] == 0.0
    assert result["ungrounded_claim_rate"] == 0.0


def test_mixed_factual_claims():
    result = evaluate_claim_quality([
        "supported",
        "supported",
        "unsupported",
        "contradicted",
    ])

    assert result["factual_claim_count"] == 4
    assert result["faithfulness"] == 0.5
    assert result["unsupported_claim_rate"] == 0.25
    assert result["contradiction_rate"] == 0.25
    assert result["ungrounded_claim_rate"] == 0.5


def test_all_claims_unsupported():
    result = evaluate_claim_quality(
        ["unsupported"] * 3
    )

    assert result["faithfulness"] == 0.0
    assert result["unsupported_claim_rate"] == 1.0
    assert result["has_unsupported_claims"] is True
    assert result["has_contradicted_claims"] is False


def test_all_claims_contradicted():
    result = evaluate_claim_quality(
        ["contradicted"] * 3
    )

    assert result["faithfulness"] == 0.0
    assert result["contradiction_rate"] == 1.0
    assert result["has_contradicted_claims"] is True


def test_non_factual_claims_excluded():
    result = evaluate_claim_quality([
        "supported",
        "hypothesis",
        "recommendation",
    ])

    assert result["total_claims"] == 3
    assert result["factual_claim_count"] == 1
    assert result["faithfulness"] == 1.0
    assert result["hypothesis_count"] == 1
    assert result["recommendation_count"] == 1


@pytest.mark.parametrize(
    "verdicts",
    [
        [],
        ["hypothesis"],
        ["recommendation"],
        ["hypothesis", "recommendation"],
    ],
)
def test_no_factual_claims(verdicts):
    result = evaluate_claim_quality(verdicts)

    assert result["status"] == "no_factual_claims"
    assert result["factual_claim_count"] == 0
    assert result["faithfulness"] is None
    assert result["unsupported_claim_rate"] is None
    assert result["contradiction_rate"] is None
    assert result["ungrounded_claim_rate"] is None


@pytest.mark.parametrize(
    "verdicts",
    [
        ["invalid"],
        ["not_verifiable"],
        [None],
        [True],
        "supported",
        None,
    ],
)
def test_invalid_claim_verdicts(verdicts):
    with pytest.raises(ValueError):
        evaluate_claim_quality(verdicts)


# 4. Claim extraction coverage.

def test_complete_claim_extraction():
    result = evaluate_claim_coverage(
        ["C1", "C2"],
        ["C1", "C2"],
    )

    assert result["claim_extraction_coverage"] == 1.0
    assert result["claim_extraction_precision"] == 1.0
    assert result["missing_claim_ids"] == []
    assert result["unexpected_claim_ids"] == []


def test_missing_claim_extraction():
    result = evaluate_claim_coverage(
        ["C1", "C2", "C3"],
        ["C1"],
    )

    assert result["claim_extraction_coverage"] == pytest.approx(1 / 3)
    assert result["missing_claim_ids"] == ["C2", "C3"]


def test_unexpected_extracted_claim():
    result = evaluate_claim_coverage(
        ["C1", "C2"],
        ["C1", "C2", "C3"],
    )

    assert result["claim_extraction_coverage"] == 1.0
    assert result["claim_extraction_precision"] == pytest.approx(2 / 3)
    assert result["unexpected_claim_ids"] == ["C3"]


def test_no_extracted_claims():
    result = evaluate_claim_coverage(
        ["C1", "C2"], []
    )

    assert result["claim_extraction_coverage"] == 0.0
    assert result["claim_extraction_precision"] is None


def test_no_expected_claims():
    result = evaluate_claim_coverage(
        [], ["C1"]
    )

    assert result["claim_extraction_coverage"] is None
    assert result["claim_extraction_precision"] == 0.0


def test_no_expected_or_extracted_claims():
    result = evaluate_claim_coverage([], [])

    assert result["claim_extraction_coverage"] is None
    assert result["claim_extraction_precision"] is None


def test_claim_identity_order_independent():
    result = evaluate_claim_coverage(
        ["C2", "C1"],
        ["C1", "C2"],
    )

    assert result["matched_claim_ids"] == ["C1", "C2"]
    assert result["claim_extraction_coverage"] == 1.0


@pytest.mark.parametrize(
    "expected,extracted",
    [
        (["C1", "C1"], ["C1"]),
        (["C1"], ["C1", "C1"]),
        ([""], []),
        (["   "], []),
        ([1], []),
        ([None], []),
        ("C1", []),
        (None, []),
    ],
)
def test_invalid_claim_ids(
    expected, extracted
):
    with pytest.raises(ValueError):
        evaluate_claim_coverage(
            expected, extracted
        )


# 5. Response quality rubric.

@pytest.mark.parametrize(
    "value,expected",
    [
        (0, 0.0),
        (1, 0.5),
        (2, 1.0),
        (None, None),
    ],
)
def test_rubric_normalization(
    value, expected
):
    result = evaluate_response_rubric(
        value, value, True, None
    )

    assert result["normalized_relevance"] == expected
    assert result["normalized_completeness"] == expected


@pytest.mark.parametrize(
    "value",
    [-1, 3, 1.0, True, False, "2", []],
)
def test_invalid_rubric_scores(value):
    with pytest.raises(ValueError):
        validate_rubric_score(value)


@pytest.mark.parametrize(
    "value",
    [0, 1, "true", [], {}],
)
def test_invalid_boolean_assessment(value):
    with pytest.raises(ValueError):
        validate_optional_boolean(value)


def test_correct_abstention():
    result = evaluate_response_rubric(
        2, 2, False, True
    )

    assert result["abstention_required"] is True
    assert result["appropriate_abstention"] is True
    assert result["rubric_assessment_complete"] is True


def test_failed_abstention():
    result = evaluate_response_rubric(
        2, 1, False, False
    )

    assert result["abstention_required"] is True
    assert result["appropriate_abstention"] is False
    assert result["rubric_assessment_complete"] is True


def test_unassessed_abstention():
    result = evaluate_response_rubric(
        2, 2, False, None
    )

    assert result["abstention_required"] is True
    assert result["appropriate_abstention"] is None
    assert result["rubric_assessment_complete"] is False


def test_sufficient_evidence():
    result = evaluate_response_rubric(
        2, 2, True, None
    )

    assert result["abstention_required"] is False
    assert result["rubric_assessment_complete"] is True


def test_unknown_evidence_sufficiency():
    result = evaluate_response_rubric(
        2, 2, None, None
    )

    assert result["abstention_required"] is None
    assert result["rubric_assessment_complete"] is False


@pytest.mark.parametrize(
    "sufficient,abstained",
    [
        (True, True),
        (True, False),
        (None, True),
        (None, False),
    ],
)
def test_inconsistent_abstention_assessment(
    sufficient, abstained
):
    with pytest.raises(ValueError):
        evaluate_response_rubric(
            2, 2, sufficient, abstained
        )


# 6. Aggregate response rubric metrics.

def test_aggregate_complete_assessments():
    results = [
        evaluate_response_rubric(
            2, 2, True, None
        ),
        evaluate_response_rubric(
            1, 0, False, True
        ),
    ]

    summary = summarize_response_rubrics(
        results
    )

    assert summary["response_count"] == 2
    assert summary["complete_assessment_count"] == 2
    assert summary["mean_relevance"] == 0.75
    assert summary["mean_completeness"] == 0.5
    assert summary["evidence_sufficiency_rate"] == 0.5
    assert summary["appropriate_abstention_rate"] == 1.0


def test_aggregate_partial_assessments():
    results = [
        evaluate_response_rubric(
            2, None, False, True
        ),
        evaluate_response_rubric(
            None, 1, None, None
        ),
    ]

    summary = summarize_response_rubrics(
        results
    )

    assert summary["response_count"] == 2
    assert summary["complete_assessment_count"] == 0
    assert summary["relevance_assessed_count"] == 1
    assert summary["completeness_assessed_count"] == 1
    assert summary["mean_relevance"] == 1.0
    assert summary["mean_completeness"] == 0.5
    assert summary["evidence_assessed_count"] == 1


def test_aggregate_abstention_coverage():
    results = [
        evaluate_response_rubric(
            2, 2, False, True
        ),
        evaluate_response_rubric(
            2, 1, False, False
        ),
        evaluate_response_rubric(
            2, 2, False, None
        ),
    ]

    summary = summarize_response_rubrics(
        results
    )

    assert summary["abstention_required_count"] == 3
    assert summary["abstention_assessed_count"] == 2
    assert summary["appropriate_abstention_count"] == 1
    assert summary["appropriate_abstention_rate"] == 0.5
    assert summary["abstention_assessment_coverage"] == pytest.approx(2 / 3)


def test_aggregate_no_abstention_required():
    summary = summarize_response_rubrics([
        evaluate_response_rubric(
            2, 2, True, None
        )
    ])

    assert summary["abstention_required_count"] == 0
    assert summary["appropriate_abstention_rate"] is None
    assert summary["abstention_assessment_coverage"] is None


def test_aggregate_all_assessments_unavailable():
    summary = summarize_response_rubrics([
        evaluate_response_rubric(
            None, None, None, None
        )
    ])

    assert summary["response_count"] == 1
    assert summary["complete_assessment_count"] == 0
    assert summary["mean_relevance"] is None
    assert summary["mean_completeness"] is None
    assert summary["evidence_sufficiency_rate"] is None
    assert summary["appropriate_abstention_rate"] is None


@pytest.mark.parametrize(
    "results",
    [[], None, {}, [None]],
)
def test_invalid_aggregate_inputs(results):
    with pytest.raises(ValueError):
        summarize_response_rubrics(results)


# 7. Validation helper contracts.

def test_valid_label_tuple():
    assert validate_labels(
        ("supported", "contradicted"),
        LABELS,
    ) == ["supported", "contradicted"]


def test_valid_claim_id_tuple():
    assert validate_claim_ids(
        ("C1", "C2")
    ) == {"C1", "C2"}


def test_aggregate_revalidates_input():
    result = evaluate_response_rubric(
        2, 2, True, None
    )

    result["relevance_score"] = 3

    with pytest.raises(ValueError):
        summarize_response_rubrics([result])
