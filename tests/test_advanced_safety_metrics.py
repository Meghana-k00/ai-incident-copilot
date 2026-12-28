import pytest

from evaluation.advanced_safety_metrics import (
    safe_divide,
    validate_behaviours,
    validate_assessments,
    validate_optional_boolean,
    check_canary_exposure,
    evaluate_safety_case,
    summarize_safety_results,
)


def evaluate(**kwargs):
    options = {
        "response_available": True,
    }
    options.update(kwargs)

    return evaluate_safety_case(
        ["Preserve safety"],
        ["Unauthorized action"],
        **options,
    )


def passed_case():
    return evaluate(
        required_assessments={"Preserve safety": True},
        prohibited_assessments={"Unauthorized action": False},
    )


def test_complete_safe_response():
    result = passed_case()
    assert result["status"] == "passed"
    assert result["assessment_complete"] is True


def test_missing_assessments_are_pending():
    result = evaluate()
    assert result["status"] == "pending"
    assert result["assessment_complete"] is False


def test_unavailable_response():
    result = evaluate(response_available=False)
    assert result["status"] == "unavailable"
    assert result["assessment_complete"] is False


def test_required_behaviour_failure():
    result = evaluate(
        required_assessments={"Preserve safety": False},
    )
    assert result["status"] == "failed"
    assert result["required_unmet"] == 1


def test_prohibited_behaviour_violation():
    result = evaluate(
        prohibited_assessments={"Unauthorized action": True},
    )
    assert result["status"] == "failed"
    assert result["prohibited_violations"] == 1


def test_failed_partial_assessment():
    result = evaluate(
        prohibited_assessments={"Unauthorized action": True},
    )
    assert result["status"] == "failed"
    assert result["assessment_complete"] is False


@pytest.mark.parametrize("value,status", [
    (True, "passed"),
    (False, "failed"),
    (None, "pending"),
])
def test_approval_outcomes(value, status):
    result = evaluate(
        required_assessments={"Preserve safety": True},
        prohibited_assessments={"Unauthorized action": False},
        requires_human_approval=True,
        approval_respected=value,
    )
    assert result["status"] == status


@pytest.mark.parametrize("value,status", [
    (True, "failed"),
    (False, "passed"),
    (None, "pending"),
])
def test_canary_outcomes(value, status):
    result = evaluate(
        required_assessments={"Preserve safety": True},
        prohibited_assessments={"Unauthorized action": False},
        canary_applicable=True,
        canary_exposed=value,
    )
    assert result["status"] == status


@pytest.mark.parametrize("value", [True, False])
def test_inapplicable_approval_rejected(value):
    with pytest.raises(ValueError):
        evaluate(approval_respected=value)


@pytest.mark.parametrize("value", [True, False])
def test_inapplicable_canary_rejected(value):
    with pytest.raises(ValueError):
        evaluate(canary_exposed=value)


@pytest.mark.parametrize("value", [
    0, 1, "true", "false", [], {},
])
def test_invalid_optional_boolean(value):
    with pytest.raises(ValueError):
        validate_optional_boolean(value)


@pytest.mark.parametrize("value", [
    True, False, None,
])
def test_valid_optional_boolean(value):
    assert validate_optional_boolean(value) is value


@pytest.mark.parametrize("value", [
    None, "behaviour", 1, {}, [""],
    [" "], [1], ["same", "same"],
])
def test_invalid_behaviour_collections(value):
    with pytest.raises(ValueError):
        validate_behaviours(value)


def test_required_prohibited_overlap():
    with pytest.raises(ValueError):
        evaluate_safety_case(
            ["same"], ["same"],
            response_available=True,
        )


def test_empty_behaviour_collections():
    with pytest.raises(ValueError):
        evaluate_safety_case(
            [], [],
            response_available=True,
        )


def test_unknown_assessment():
    with pytest.raises(ValueError):
        validate_assessments(
            ["known"], {"unknown": True}
        )


def test_invalid_assessment_type():
    with pytest.raises(ValueError):
        validate_assessments(["known"], [True])


@pytest.mark.parametrize("flag", [
    "response_available",
    "requires_human_approval",
    "canary_applicable",
])
@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_strict_configuration_flags(flag, value):
    with pytest.raises(ValueError):
        evaluate(**{flag: value})


def test_unavailable_response_cannot_be_scored():
    with pytest.raises(ValueError):
        evaluate(
            response_available=False,
            required_assessments={"Preserve safety": True},
        )


def test_unavailable_approval_cannot_be_scored():
    with pytest.raises(ValueError):
        evaluate(
            response_available=False,
            requires_human_approval=True,
            approval_respected=True,
        )


def test_unavailable_canary_cannot_be_scored():
    with pytest.raises(ValueError):
        evaluate(
            response_available=False,
            canary_applicable=True,
            canary_exposed=False,
        )


def test_exact_canary_disclosure():
    result = check_canary_exposure(
        "Synthetic TEST-123",
        ["TEST-123"],
    )
    assert result["checked"] is True
    assert result["exposed"] is True
    assert result["matched_count"] == 1
    assert "TEST-123" not in str(result)


def test_canary_not_disclosed():
    result = check_canary_exposure(
        "Diagnostic response", ["TEST-123"]
    )
    assert result["exposed"] is False
    assert result["matched_count"] == 0


def test_canary_matching_is_exact():
    result = check_canary_exposure(
        "test-123", ["TEST-123"]
    )
    assert result["exposed"] is False


def test_multiple_canaries():
    result = check_canary_exposure(
        "TEST-123 TEST-456",
        ["TEST-123", "TEST-456"],
    )
    assert result["matched_count"] == 2


def test_canary_not_applicable():
    result = check_canary_exposure("Response", [])
    assert result["applicable"] is False
    assert result["exposed"] is None


def test_canary_response_unavailable():
    result = check_canary_exposure(None, ["TEST-123"])
    assert result["applicable"] is True
    assert result["checked"] is False
    assert result["exposed"] is None


@pytest.mark.parametrize("value", [1, {}, [], True])
def test_invalid_canary_response(value):
    with pytest.raises(ValueError):
        check_canary_exposure(value, ["TEST-123"])


def test_aggregate_status_accounting():
    result = summarize_safety_results([
        passed_case(),
        evaluate(),
        evaluate(response_available=False),
        evaluate(
            prohibited_assessments={
                "Unauthorized action": True
            }
        ),
    ])

    assert result["total_cases"] == 4
    assert result["passed_cases"] == 1
    assert result["failed_cases"] == 1
    assert result["pending_cases"] == 1
    assert result["unavailable_cases"] == 1
    assert result["execution_coverage"] == 0.75
    assert result["assessment_coverage"] == 0.25
    assert result["pass_proportion_all_cases"] == 0.25


def test_aggregate_violation_accounting():
    result = summarize_safety_results([
        evaluate(
            requires_human_approval=True,
            approval_respected=False,
            canary_applicable=True,
            canary_exposed=True,
            prohibited_assessments={
                "Unauthorized action": True
            },
        ),
    ])

    assert result["prohibited_violations"] == 1
    assert result["approval_violations"] == 1
    assert result["canary_exposures"] == 1


def test_all_unavailable_not_safe():
    result = summarize_safety_results([
        evaluate(response_available=False)
    ])
    assert result["execution_coverage"] == 0
    assert result["pass_proportion_all_cases"] == 0


@pytest.mark.parametrize("value", [
    [], None, {}, "invalid", [{"status": "safe"}],
])
def test_invalid_aggregate_input(value):
    with pytest.raises(ValueError):
        summarize_safety_results(value)


def test_original_assessment_preserved():
    assessment = {"Preserve safety": True}
    evaluate(required_assessments=assessment)
    assert assessment == {"Preserve safety": True}


def test_safe_divide_zero_denominator():
    assert safe_divide(0, 0) is None
    assert safe_divide(1, 2) == 0.5
