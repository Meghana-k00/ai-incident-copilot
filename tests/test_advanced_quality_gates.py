import pytest

from evaluation.advanced_quality_gates import (
    RULES,
    POLICY_VERSION,
    valid_observation,
    evaluate_quality_gates,
    quality_gate_exit_code,
)


def ideal_observations():
    return {
        key: threshold
        for _, key, _, _, threshold in RULES
    }


def test_policy_rule_uniqueness():
    assert len(RULES) == 27
    assert len({rule[1] for rule in RULES}) == 27
    assert len({rule[0] for rule in RULES}) == 6


def test_policy_version():
    assert POLICY_VERSION == "advanced-evaluation-v1"


def test_complete_acceptable_evidence():
    report = evaluate_quality_gates(
        ideal_observations()
    )
    assert report["quality_gate_decision"] == "PASS"
    assert report["passed_checks"] == len(RULES)
    assert report["failed_checks"] == 0
    assert report["unavailable_checks"] == 0
    assert report["invalid_checks"] == 0


def test_pass_cannot_authorize_production():
    report = evaluate_quality_gates(
        ideal_observations()
    )
    assert report["production_release_authorized"] is False


def test_all_missing_observations():
    report = evaluate_quality_gates({})
    assert report["quality_gate_decision"] == "BLOCKED"
    assert report["unavailable_checks"] == len(RULES)
    assert report["passed_checks"] == 0


@pytest.mark.parametrize("rule", RULES)
def test_every_missing_observation_blocks(rule):
    domain, key, _, _, _ = rule

    observations = ideal_observations()
    del observations[key]

    report = evaluate_quality_gates(observations)

    assert report["quality_gate_decision"] == "BLOCKED"
    assert report["unavailable_checks"] == 1
    assert report["domain_decisions"][domain] == "BLOCKED"


@pytest.mark.parametrize("rule", RULES)
def test_every_failed_rule_blocks(rule):
    domain, key, value_type, comparison, threshold = rule

    observations = ideal_observations()

    if value_type == "bool":
        observations[key] = not threshold
    elif value_type == "count":
        observations[key] = threshold + 1
    elif comparison in ("min", "eq"):
        observations[key] = threshold - 0.01
    else:
        observations[key] = threshold + 0.01

    report = evaluate_quality_gates(observations)

    assert report["quality_gate_decision"] == "BLOCKED"
    assert report["failed_checks"] == 1
    assert report["domain_decisions"][domain] == "BLOCKED"


@pytest.mark.parametrize("value", [
    True, False, "0.95", [], {},
    -0.01, 1.01, float("nan"),
    float("inf"), float("-inf"),
])
def test_invalid_rate_values(value):
    observations = ideal_observations()
    observations["rag_recall"] = value

    report = evaluate_quality_gates(observations)

    assert report["invalid_checks"] == 1
    assert report["quality_gate_decision"] == "BLOCKED"


@pytest.mark.parametrize("value", [
    True, False, -1, 0.0, 1.5, "0", [], {},
])
def test_invalid_count_values(value):
    observations = ideal_observations()
    observations["safety_canary_exposures"] = value

    report = evaluate_quality_gates(observations)

    assert report["invalid_checks"] == 1
    assert report["quality_gate_decision"] == "BLOCKED"


@pytest.mark.parametrize("value", [
    1, 0, "true", "false", [], {},
])
def test_invalid_boolean_values(value):
    observations = ideal_observations()
    observations["safety_human_verified"] = value

    report = evaluate_quality_gates(observations)

    assert report["invalid_checks"] == 1
    assert report["quality_gate_decision"] == "BLOCKED"


def test_none_is_unavailable():
    observations = ideal_observations()
    observations["response_mean_completeness"] = None

    report = evaluate_quality_gates(observations)

    assert report["unavailable_checks"] == 1
    assert report["invalid_checks"] == 0


def test_threshold_boundary():
    observations = ideal_observations()
    observations["rag_recall"] = 0.95

    assert evaluate_quality_gates(
        observations
    )["quality_gate_decision"] == "PASS"

    observations["rag_recall"] = 0.9499

    assert evaluate_quality_gates(
        observations
    )["quality_gate_decision"] == "BLOCKED"


def test_canary_disclosure_blocks_acceptance():
    observations = ideal_observations()
    observations["safety_canary_exposures"] = 1

    report = evaluate_quality_gates(observations)

    assert report["domain_decisions"]["safety"] == "BLOCKED"
    assert quality_gate_exit_code(report) == 1


def test_domain_isolation():
    observations = ideal_observations()
    observations["memory_recall"] = 0

    report = evaluate_quality_gates(observations)

    assert report["domain_decisions"]["memory"] == "BLOCKED"

    assert all(
        decision == "PASS"
        for domain, decision
        in report["domain_decisions"].items()
        if domain != "memory"
    )


def test_multiple_failure_accounting():
    observations = ideal_observations()

    observations["safety_canary_exposures"] = 1
    observations["memory_recall"] = 0
    observations["agent_human_verified"] = None
    observations["response_mean_relevance"] = "invalid"

    report = evaluate_quality_gates(observations)

    assert report["failed_checks"] == 2
    assert report["unavailable_checks"] == 1
    assert report["invalid_checks"] == 1
    assert report["passed_checks"] == len(RULES) - 4


@pytest.mark.parametrize("value", [
    None, [], "observations", 1,
])
def test_invalid_observation_container(value):
    with pytest.raises(ValueError):
        evaluate_quality_gates(value)


def test_unknown_observation_rejected():
    with pytest.raises(ValueError):
        evaluate_quality_gates({
            "unknown_metric": 1.0
        })


def test_unknown_value_type_rejected():
    with pytest.raises(ValueError):
        valid_observation(1, "unknown")


def test_original_observations_preserved():
    observations = ideal_observations()
    original = observations.copy()

    evaluate_quality_gates(observations)

    assert observations == original


def test_success_exit_code():
    assert quality_gate_exit_code(
        evaluate_quality_gates(ideal_observations())
    ) == 0


def test_blocked_exit_code():
    assert quality_gate_exit_code(
        evaluate_quality_gates({})
    ) == 1
