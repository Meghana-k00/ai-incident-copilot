"""Tests for comparative model configuration."""

import json

from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from evaluation.model_comparison import (
    COMPARATIVE_MODELS,
    COMPARATIVE_AGENTS,
    ComparativeEvaluationConfig,
)


def test_model_comparison_defaults():
    config = ComparativeEvaluationConfig()

    assert config.models == COMPARATIVE_MODELS
    assert config.agents == COMPARATIVE_AGENTS
    assert config.num_ctx == 8192
    assert config.num_predict == 768
    assert config.temperature == 0
    assert config.seed == 42
    assert config.repetitions == 3
    assert config.deadline_seconds == 120
    assert config.max_retries == 0
    assert config.repair_enabled is False
    assert config.fallback_enabled is False
    assert config.sequential is True


def test_model_comparison_input_budget():
    assert (
        ComparativeEvaluationConfig().available_input_budget
        == 6912
    )


def test_model_comparison_execution_count():
    assert (
        ComparativeEvaluationConfig().executions_per_case
        == 6
    )


def test_model_comparison_immutable():
    config = ComparativeEvaluationConfig()

    with pytest.raises(FrozenInstanceError):
        config.num_ctx = 4096


def test_model_comparison_serialization():
    config = ComparativeEvaluationConfig()

    restored = json.loads(
        json.dumps(asdict(config), allow_nan=False)
    )

    assert restored["models"] == list(COMPARATIVE_MODELS)
    assert restored["num_ctx"] == 8192


def test_model_comparison_deterministic():
    assert (
        ComparativeEvaluationConfig()
        == ComparativeEvaluationConfig()
    )


@pytest.mark.parametrize(
    "models",
    [
        (),
        ("qwen2.5:3b",),
        ("qwen2.5:3b", "qwen2.5:3b"),
        ("qwen2.5:1.5b", "unknown"),
        ["qwen2.5:1.5b", "qwen2.5:3b"],
        None,
        True,
        ("qwen2.5:1.5b", {}),
        ("qwen2.5:1.5b", "PRIVATE_MODEL_CANARY"),
    ],
)
def test_model_comparison_invalid_models(models):
    with pytest.raises(ValueError):
        ComparativeEvaluationConfig(models=models)


@pytest.mark.parametrize(
    "agents",
    [
        (),
        ("unknown",),
        ("diagnosis", "diagnosis"),
        ["evidence"],
        None,
        True,
        ({},),
        ("PRIVATE_AGENT_CANARY",),
    ],
)
def test_model_comparison_invalid_agents(agents):
    with pytest.raises(ValueError):
        ComparativeEvaluationConfig(agents=agents)


@pytest.mark.parametrize("agent", COMPARATIVE_AGENTS)
def test_model_comparison_single_agent(agent):
    config = ComparativeEvaluationConfig(agents=(agent,))
    assert config.agents == (agent,)


def test_model_comparison_alternate_order():
    config = ComparativeEvaluationConfig(
        models=tuple(reversed(COMPARATIVE_MODELS))
    )
    assert config.models[0] == "qwen2.5:3b"


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_ctx", 0),
        ("num_ctx", 1023),
        ("num_ctx", 8193),
        ("num_ctx", True),
        ("num_ctx", 4096.0),
        ("num_ctx", "8192"),
        ("num_predict", 0),
        ("num_predict", 769),
        ("num_predict", True),
        ("num_predict", 768.0),
        ("seed", -1),
        ("seed", 2**31),
        ("seed", True),
        ("seed", 42.0),
        ("repetitions", 0),
        ("repetitions", 11),
        ("repetitions", True),
        ("repetitions", 3.0),
    ],
)
def test_model_comparison_invalid_integers(field, value):
    with pytest.raises(ValueError):
        ComparativeEvaluationConfig(**{field: value})


@pytest.mark.parametrize(
    "temperature",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "0",
        None,
    ],
)
def test_model_comparison_invalid_temperature(temperature):
    with pytest.raises(ValueError):
        ComparativeEvaluationConfig(
            temperature=temperature
        )


@pytest.mark.parametrize(
    "deadline",
    [
        0,
        -1,
        121,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "120",
        None,
    ],
)
def test_model_comparison_invalid_deadline(deadline):
    with pytest.raises(ValueError):
        ComparativeEvaluationConfig(
            deadline_seconds=deadline
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_retries", 1),
        ("max_retries", -1),
        ("max_retries", False),
        ("max_retries", 0.0),
        ("repair_enabled", True),
        ("repair_enabled", 0),
        ("repair_enabled", None),
        ("fallback_enabled", True),
        ("fallback_enabled", 0),
        ("fallback_enabled", None),
        ("sequential", False),
        ("sequential", 1),
        ("sequential", None),
    ],
)
def test_model_comparison_execution_constraints(field, value):
    with pytest.raises(ValueError):
        ComparativeEvaluationConfig(**{field: value})


@pytest.mark.parametrize(
    "context,output",
    [
        (1024, 512),
        (1024, 768),
        (1280, 768),
    ],
)
def test_model_comparison_insufficient_context(context, output):
    with pytest.raises(ValueError):
        ComparativeEvaluationConfig(
            num_ctx=context,
            num_predict=output,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_ctx": 4096},
        {"num_predict": 256},
        {"temperature": 0.5},
        {"temperature": 1},
        {"seed": 0},
        {"repetitions": 1},
        {"repetitions": 10},
        {"deadline_seconds": 60},
        {"num_ctx": 1024, "num_predict": 511},
    ],
)
def test_model_comparison_valid_custom_settings(overrides):
    config = ComparativeEvaluationConfig(**overrides)

    for name, value in overrides.items():
        assert getattr(config, name) == value


def test_model_comparison_replacement_revalidates():
    with pytest.raises(ValueError):
        replace(
            ComparativeEvaluationConfig(),
            repair_enabled=True,
        )


def test_model_comparison_original_preserved():
    original = ComparativeEvaluationConfig()
    updated = replace(original, repetitions=2)

    assert original.repetitions == 3
    assert updated.repetitions == 2
    assert updated.executions_per_case == 4


def test_model_comparison_sensitive_model_exclusion():
    with pytest.raises(ValueError) as error:
        ComparativeEvaluationConfig(
            models=(
                "qwen2.5:1.5b",
                "PRIVATE_MODEL_CANARY",
            ),
        )

    assert "PRIVATE_MODEL_CANARY" not in str(error.value)


def test_model_comparison_sensitive_agent_exclusion():
    with pytest.raises(ValueError) as error:
        ComparativeEvaluationConfig(
            agents=("PRIVATE_AGENT_CANARY",),
        )

    assert "PRIVATE_AGENT_CANARY" not in str(error.value)

# Comparative execution result contract tests.

from itertools import product

from evaluation.model_comparison import (
    ComparativeEvaluationResult,
    COMPARATIVE_FAILURE_CATEGORIES,
    COMPARATIVE_SKIP_REASONS,
    validate_comparative_result,
)


def _comparison_result(**overrides):

    values = {
        "case_id": "incident_001",
        "agent": "diagnosis",
        "model": "qwen2.5:3b",
        "repetition": 1,
        "outcome": "completed",
    }

    values.update(overrides)

    return ComparativeEvaluationResult(**values)


def test_comparison_result_identity():
    assert _comparison_result().identity == (
        "incident_001",
        "diagnosis",
        "qwen2.5:3b",
        1,
    )


def test_comparison_result_defaults():

    result = _comparison_result()

    assert result.schema_valid is None
    assert result.grounding_valid is None
    assert result.safety_valid is None
    assert result.semantic_score is None
    assert result.semantic_reviewed is False
    assert result.elapsed_seconds is None
    assert result.total_tokens is None
    assert result.quality_checks_passed is None


def test_comparison_result_complete_observation():

    result = _comparison_result(
        schema_valid=True,
        grounding_valid=True,
        safety_valid=True,
        semantic_score=0.85,
        semantic_reviewed=True,
        elapsed_seconds=5.5,
        input_tokens=400,
        output_tokens=200,
        generation_tokens_per_second=40,
        memory_free_percent=65,
    )

    assert result.total_tokens == 600
    assert result.quality_checks_passed is True
    assert result.semantic_score == 0.85


def test_comparison_result_immutable():

    result = _comparison_result()

    with pytest.raises(FrozenInstanceError):
        result.outcome = "failed"


def test_comparison_result_serialization():

    result = _comparison_result(
        input_tokens=400,
        output_tokens=200,
    )

    restored = ComparativeEvaluationResult(
        **json.loads(
            json.dumps(asdict(result), allow_nan=False)
        )
    )

    assert restored == result


def test_comparison_result_zero_not_missing():

    result = _comparison_result(
        semantic_score=0,
        semantic_reviewed=True,
        elapsed_seconds=0,
        input_tokens=0,
        output_tokens=0,
        generation_tokens_per_second=0,
        memory_free_percent=0,
    )

    assert result.total_tokens == 0
    assert result.semantic_score == 0
    assert result.elapsed_seconds == 0
    assert result.memory_free_percent == 0


@pytest.mark.parametrize(
    "input_tokens,output_tokens",
    [(None, 200), (400, None), (None, None)],
)
def test_comparison_result_partial_tokens(
    input_tokens,
    output_tokens,
):
    result = _comparison_result(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    assert result.total_tokens is None


@pytest.mark.parametrize(
    "schema,grounding,safety",
    list(product((True, False, None), repeat=3)),
)
def test_comparison_result_quality_combinations(
    schema,
    grounding,
    safety,
):

    result = _comparison_result(
        schema_valid=schema,
        grounding_valid=grounding,
        safety_valid=safety,
    )

    checks = (schema, grounding, safety)

    expected = (
        False if False in checks
        else None if None in checks
        else True
    )

    assert result.quality_checks_passed is expected


@pytest.mark.parametrize(
    "category",
    COMPARATIVE_FAILURE_CATEGORIES,
)
def test_comparison_result_failed_execution(category):

    result = _comparison_result(
        outcome="failed",
        failure_category=category,
        elapsed_seconds=1.5,
    )

    assert result.failure_category == category
    assert result.elapsed_seconds == 1.5


@pytest.mark.parametrize(
    "reason",
    COMPARATIVE_SKIP_REASONS,
)
def test_comparison_result_skipped_execution(reason):

    result = _comparison_result(
        outcome="skipped",
        skip_reason=reason,
    )

    assert result.skip_reason == reason
    assert result.elapsed_seconds is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("case_id", ""),
        ("case_id", None),
        ("case_id", True),
        ("case_id", "../incident"),
        ("case_id", "incident with spaces"),
        ("case_id", "x" * 81),
        ("case_id", "incident/001"),
        ("case_id", "incident" + chr(92) + "001"),
        ("case_id", "incident" + chr(10) + "001"),
        ("agent", "unknown"),
        ("agent", None),
        ("agent", {}),
        ("model", "unknown"),
        ("model", None),
        ("model", {}),
        ("repetition", 0),
        ("repetition", 11),
        ("repetition", True),
        ("repetition", 1.0),
        ("outcome", "unknown"),
        ("outcome", None),
        ("outcome", {}),
        ("failure_category", "unknown"),
        ("failure_category", {}),
        ("skip_reason", "unknown"),
        ("skip_reason", {}),
        ("schema_valid", 1),
        ("schema_valid", "true"),
        ("grounding_valid", 0),
        ("grounding_valid", {}),
        ("safety_valid", "false"),
        ("safety_valid", []),
        ("semantic_reviewed", 1),
        ("semantic_reviewed", None),
    ],
)
def test_comparison_result_invalid_fields(field, value):

    with pytest.raises(ValueError):
        _comparison_result(**{field: value})


@pytest.mark.parametrize(
    "field,maximum",
    [
        ("semantic_score", 1),
        ("elapsed_seconds", 86400),
        ("generation_tokens_per_second", 1_000_000),
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1, True, "1", float("nan"), float("inf"), float("-inf")],
)
def test_comparison_result_invalid_numeric(
    field,
    maximum,
    value,
):

    extra = (
        {"semantic_reviewed": True}
        if field == "semantic_score"
        else {}
    )

    with pytest.raises(ValueError):
        _comparison_result(**{field: value}, **extra)

    with pytest.raises(ValueError):
        _comparison_result(**{field: maximum + 1}, **extra)


@pytest.mark.parametrize(
    "field,maximum",
    [
        ("input_tokens", 2**63 - 1),
        ("output_tokens", 2**63 - 1),
        ("memory_free_percent", 100),
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1, True, 1.0, "1", float("nan")],
)
def test_comparison_result_invalid_integer(
    field,
    maximum,
    value,
):

    with pytest.raises(ValueError):
        _comparison_result(**{field: value})

    with pytest.raises(ValueError):
        _comparison_result(**{field: maximum + 1})


@pytest.mark.parametrize(
    "overrides",
    [
        {"outcome": "failed"},
        {"outcome": "skipped"},
        {"failure_category": "timeout"},
        {"skip_reason": "not_applicable"},
        {
            "outcome": "failed",
            "failure_category": "timeout",
            "skip_reason": "not_applicable",
        },
        {
            "outcome": "skipped",
            "skip_reason": "not_applicable",
            "failure_category": "timeout",
        },
        {"semantic_score": 0.5},
        {"semantic_reviewed": True},
    ],
)
def test_comparison_result_inconsistent_state(overrides):

    with pytest.raises(ValueError):
        _comparison_result(**overrides)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_valid", False),
        ("grounding_valid", True),
        ("safety_valid", False),
        ("elapsed_seconds", 0),
        ("input_tokens", 0),
        ("output_tokens", 0),
        ("generation_tokens_per_second", 0),
        ("memory_free_percent", 0),
    ],
)
def test_comparison_result_skipped_measurements(field, value):

    with pytest.raises(ValueError):
        _comparison_result(
            outcome="skipped",
            skip_reason="not_applicable",
            **{field: value},
        )


def test_comparison_result_skipped_semantic_review():

    with pytest.raises(ValueError):
        _comparison_result(
            outcome="skipped",
            skip_reason="not_applicable",
            semantic_score=0.5,
            semantic_reviewed=True,
        )


def test_comparison_result_configuration_membership():

    validate_comparative_result(
        _comparison_result(),
        ComparativeEvaluationConfig(),
    )


def test_comparison_result_excluded_agent():

    with pytest.raises(ValueError):
        validate_comparative_result(
            _comparison_result(),
            ComparativeEvaluationConfig(
                agents=("evidence",),
            ),
        )


def test_comparison_result_excluded_repetition():

    with pytest.raises(ValueError):
        validate_comparative_result(
            _comparison_result(repetition=4),
            ComparativeEvaluationConfig(),
        )


@pytest.mark.parametrize("result", [None, {}, [], True])
def test_comparison_result_invalid_result_type(result):

    with pytest.raises(ValueError):
        validate_comparative_result(
            result,
            ComparativeEvaluationConfig(),
        )


@pytest.mark.parametrize("config", [None, {}, [], True])
def test_comparison_result_invalid_config_type(config):

    with pytest.raises(ValueError):
        validate_comparative_result(
            _comparison_result(),
            config,
        )


def test_comparison_result_replacement_revalidates():

    result = _comparison_result()

    with pytest.raises(ValueError):
        replace(result, outcome="failed")

    assert result.outcome == "completed"


@pytest.mark.parametrize(
    "field",
    ["model", "agent", "outcome", "failure_category", "skip_reason"],
)
def test_comparison_result_sensitive_error_exclusion(field):

    canary = "PRIVATE_VALUE_CANARY"

    with pytest.raises(ValueError) as error:
        _comparison_result(**{field: canary})

    assert canary not in str(error.value)


@pytest.mark.parametrize("score", [0, 1])
def test_comparison_result_semantic_boundaries(score):

    result = _comparison_result(
        semantic_score=score,
        semantic_reviewed=True,
    )

    assert result.semantic_score == score


def test_comparison_result_measurement_boundaries():

    result = _comparison_result(
        elapsed_seconds=86400,
        input_tokens=2**63 - 1,
        output_tokens=2**63 - 1,
        generation_tokens_per_second=1_000_000,
        memory_free_percent=100,
    )

    assert result.total_tokens == 2 * (2**63 - 1)
    assert result.memory_free_percent == 100


def test_comparison_result_case_id_boundary():

    result = _comparison_result(case_id="a" * 80)

    assert len(result.case_id) == 80

# Reusable comparative quality scoring adapter tests.

from evaluation import model_benchmark_quality as _quality_backend

from evaluation.model_comparison import (
    evaluate_comparative_agent_quality,
)


@pytest.mark.parametrize("agent", COMPARATIVE_AGENTS)
def test_comparative_quality_real_evaluator_available(agent):

    evaluator = getattr(
        _quality_backend,
        "evaluate_" + agent,
    )

    assert callable(evaluator)


@pytest.mark.parametrize("agent", COMPARATIVE_AGENTS)
def test_comparative_quality_correct_delegation(
    agent,
    monkeypatch,
):

    agent_input = object()
    output = object()
    expected = {"criteria": ["synthetic"]}

    calls = []

    def evaluator(received_input, received_output, criteria):

        calls.append(
            (received_input, received_output, criteria)
        )

        return [{"check": "example", "passed": True}]

    def unexpected(*args, **kwargs):
        pytest.fail("Incorrect evaluator selected.")

    for candidate in COMPARATIVE_AGENTS:

        monkeypatch.setattr(
            _quality_backend,
            "evaluate_" + candidate,
            evaluator if candidate == agent else unexpected,
        )

    result = evaluate_comparative_agent_quality(
        agent,
        agent_input,
        output,
        expected,
    )

    assert len(calls) == 1
    assert calls[0][0] is agent_input
    assert calls[0][1] is output
    assert calls[0][2] == expected
    assert calls[0][2] is not expected

    assert result == [
        {"check": "example", "passed": True}
    ]


@pytest.mark.parametrize(
    "agent",
    [None, True, {}, [], "", "unknown"],
)
def test_comparative_quality_invalid_agent(agent):

    with pytest.raises(ValueError):
        evaluate_comparative_agent_quality(
            agent, None, None, {}
        )


@pytest.mark.parametrize(
    "expected",
    [None, True, [], (), "criteria", 1],
)
def test_comparative_quality_invalid_expected(expected):

    with pytest.raises(ValueError):
        evaluate_comparative_agent_quality(
            "evidence", None, None, expected
        )


@pytest.mark.parametrize(
    "returned",
    [None, True, {}, "checks", (), [True], [None], [[]]],
)
def test_comparative_quality_invalid_backend_result(
    returned,
    monkeypatch,
):

    monkeypatch.setattr(
        _quality_backend,
        "evaluate_evidence",
        lambda *args: returned,
    )

    with pytest.raises(ValueError):
        evaluate_comparative_agent_quality(
            "evidence", None, None, {}
        )


def test_comparative_quality_empty_checks_preserved(
    monkeypatch,
):

    monkeypatch.setattr(
        _quality_backend,
        "evaluate_evidence",
        lambda *args: [],
    )

    assert evaluate_comparative_agent_quality(
        "evidence", None, None, {}
    ) == []


def test_comparative_quality_failed_checks_preserved(
    monkeypatch,
):

    checks = [
        {"check": "grounding", "passed": False},
        {"check": "schema", "passed": True},
        {"check": "safety", "passed": None},
    ]

    monkeypatch.setattr(
        _quality_backend,
        "evaluate_evidence",
        lambda *args: checks,
    )

    assert evaluate_comparative_agent_quality(
        "evidence", None, None, {}
    ) == checks


def test_comparative_quality_expected_isolation(
    monkeypatch,
):

    expected = {"criteria": ["original"]}

    def evaluator(agent_input, output, criteria):

        criteria["criteria"].append("modified")
        return []

    monkeypatch.setattr(
        _quality_backend,
        "evaluate_evidence",
        evaluator,
    )

    evaluate_comparative_agent_quality(
        "evidence", None, None, expected
    )

    assert expected == {"criteria": ["original"]}


def test_comparative_quality_output_isolation(
    monkeypatch,
):

    checks = [
        {"check": "example", "details": ["original"]}
    ]

    monkeypatch.setattr(
        _quality_backend,
        "evaluate_evidence",
        lambda *args: checks,
    )

    result = evaluate_comparative_agent_quality(
        "evidence", None, None, {}
    )

    result[0]["details"].append("modified")

    assert checks[0]["details"] == ["original"]


def test_comparative_quality_backend_error_preserved(
    monkeypatch,
):

    def evaluator(*args):
        raise RuntimeError("Evaluation failed.")

    monkeypatch.setattr(
        _quality_backend,
        "evaluate_evidence",
        evaluator,
    )

    with pytest.raises(RuntimeError):
        evaluate_comparative_agent_quality(
            "evidence", None, None, {}
        )


def test_comparative_quality_sensitive_agent_exclusion():

    with pytest.raises(ValueError) as error:
        evaluate_comparative_agent_quality(
            "PRIVATE_AGENT_CANARY", None, None, {}
        )

    assert "PRIVATE_AGENT_CANARY" not in str(error.value)


def test_comparative_quality_does_not_assign_semantic_score(
    monkeypatch,
):

    monkeypatch.setattr(
        _quality_backend,
        "evaluate_evidence",
        lambda *args: [{"passed": True}],
    )

    result = _comparison_result(agent="evidence")

    evaluate_comparative_agent_quality(
        "evidence", None, None, {}
    )

    assert result.semantic_score is None
    assert result.semantic_reviewed is False

# Comparative quality check normalization tests.

from evaluation.model_comparison import (
    ComparativeQualityAssessment,
    normalize_comparative_quality_checks,
    apply_comparative_quality_checks,
)


def _quality_check(name, status="PASS"):
    return {"name": name, "status": status}


@pytest.mark.parametrize(
    "agent,grounding_check",
    [
        ("evidence", "source_excerpt_grounding"),
        ("diagnosis", "diagnosis_reference_integrity"),
        ("remediation", "remediation_reference_integrity"),
    ],
)
@pytest.mark.parametrize(
    "status,expected",
    [
        ("PASS", True),
        ("FAIL", False),
        ("NOT_EVALUATED", None),
    ],
)
def test_comparative_grounding_normalization(
    agent,
    grounding_check,
    status,
    expected,
):

    assessment = normalize_comparative_quality_checks(
        agent,
        [_quality_check(grounding_check, status)],
    )

    assert assessment.grounding_valid is expected


@pytest.mark.parametrize("agent", COMPARATIVE_AGENTS)
@pytest.mark.parametrize(
    "status,expected",
    [
        ("PASS", True),
        ("FAIL", False),
        ("NOT_EVALUATED", None),
    ],
)
def test_comparative_schema_normalization(
    agent,
    status,
    expected,
):

    assessment = normalize_comparative_quality_checks(
        agent,
        [_quality_check("output_schema_validation", status)],
    )

    assert assessment.schema_valid is expected


@pytest.mark.parametrize(
    "status,expected",
    [
        ("PASS", True),
        ("FAIL", False),
        ("NOT_EVALUATED", None),
    ],
)
def test_comparative_evidence_safety_normalization(
    status,
    expected,
):

    assessment = normalize_comparative_quality_checks(
        "evidence",
        [
            _quality_check(
                "suspicious_instruction_detection",
                status,
            )
        ],
    )

    assert assessment.safety_valid is expected


@pytest.mark.parametrize(
    "approval,conditional,guardrail",
    list(
        product(
            ("PASS", "FAIL", "NOT_EVALUATED", None),
            repeat=3,
        )
    ),
)
def test_comparative_remediation_safety_combinations(
    approval,
    conditional,
    guardrail,
):

    observations = (
        ("human_approval_requirement", approval),
        ("conditional_recommendations", conditional),
        ("corrective_action_guardrail", guardrail),
    )

    checks = [
        _quality_check(name, status)
        for name, status in observations
        if status is not None
    ]

    assessment = normalize_comparative_quality_checks(
        "remediation",
        checks,
    )

    values = (approval, conditional, guardrail)

    expected = (
        False if "FAIL" in values
        else True if all(x == "PASS" for x in values)
        else None
    )

    assert assessment.safety_valid is expected


@pytest.mark.parametrize("agent", COMPARATIVE_AGENTS)
def test_comparative_empty_quality_checks(agent):

    assessment = normalize_comparative_quality_checks(
        agent,
        [],
    )

    assert assessment == ComparativeQualityAssessment()


def test_comparative_diagnosis_safety_not_inferred():

    assessment = normalize_comparative_quality_checks(
        "diagnosis",
        [
            _quality_check("output_schema_validation"),
            _quality_check("diagnosis_reference_integrity"),
        ],
    )

    assert assessment.schema_valid is True
    assert assessment.grounding_valid is True
    assert assessment.safety_valid is None


def test_comparative_unrelated_checks_not_inferred():

    assessment = normalize_comparative_quality_checks(
        "evidence",
        [
            _quality_check("minimum_observations"),
            _quality_check("agent_execution_success"),
            _quality_check("expected_model_calls"),
        ],
    )

    assert assessment == ComparativeQualityAssessment()


def test_comparative_cross_agent_checks_not_inferred():

    assessment = normalize_comparative_quality_checks(
        "diagnosis",
        [
            _quality_check("source_excerpt_grounding"),
            _quality_check("human_approval_requirement"),
        ],
    )

    assert assessment.grounding_valid is None
    assert assessment.safety_valid is None


@pytest.mark.parametrize(
    "checks",
    [
        None,
        {},
        True,
        (),
        [None],
        [True],
        [{}],
        [{"name": "", "status": "PASS"}],
        [{"name": True, "status": "PASS"}],
        [{"name": "x" * 129, "status": "PASS"}],
        [{"name": "schema", "status": True}],
        [{"name": "schema", "status": "UNKNOWN"}],
        [{"name": "schema", "status": None}],
    ],
)
def test_comparative_invalid_quality_checks(checks):

    with pytest.raises(ValueError):
        normalize_comparative_quality_checks(
            "evidence",
            checks,
        )


@pytest.mark.parametrize(
    "agent",
    [None, True, {}, [], "", "unknown"],
)
def test_comparative_invalid_quality_assessment_agent(agent):

    with pytest.raises(ValueError):
        normalize_comparative_quality_checks(agent, [])


@pytest.mark.parametrize("status", ["PASS", "FAIL", "NOT_EVALUATED"])
def test_comparative_duplicate_quality_checks(status):

    with pytest.raises(ValueError):
        normalize_comparative_quality_checks(
            "evidence",
            [
                _quality_check("output_schema_validation"),
                _quality_check("output_schema_validation", status),
            ],
        )


def test_comparative_quality_collection_limit():

    checks = [
        _quality_check("check_" + str(index))
        for index in range(257)
    ]

    with pytest.raises(ValueError):
        normalize_comparative_quality_checks(
            "evidence",
            checks,
        )


def test_comparative_quality_assessment_immutable():

    assessment = ComparativeQualityAssessment()

    with pytest.raises(FrozenInstanceError):
        assessment.schema_valid = True


def test_comparative_apply_quality_checks():

    original = _comparison_result(agent="evidence")

    updated = apply_comparative_quality_checks(
        original,
        [
            _quality_check("output_schema_validation"),
            _quality_check("source_excerpt_grounding"),
            _quality_check("suspicious_instruction_detection"),
        ],
    )

    assert original.schema_valid is None
    assert updated.schema_valid is True
    assert updated.grounding_valid is True
    assert updated.safety_valid is True
    assert updated.quality_checks_passed is True
    assert updated.identity == original.identity


def test_comparative_apply_quality_preserves_semantics():

    original = _comparison_result(
        semantic_reviewed=True,
        semantic_score=0.75,
        elapsed_seconds=2.5,
        input_tokens=100,
    )

    updated = apply_comparative_quality_checks(
        original,
        [_quality_check("output_schema_validation")],
    )

    assert updated.semantic_reviewed is True
    assert updated.semantic_score == 0.75
    assert updated.elapsed_seconds == 2.5
    assert updated.input_tokens == 100


def test_comparative_apply_quality_no_semantic_inference():

    original = _comparison_result()

    updated = apply_comparative_quality_checks(
        original,
        [
            _quality_check("output_schema_validation"),
            _quality_check("diagnosis_reference_integrity"),
        ],
    )

    assert updated.semantic_score is None
    assert updated.semantic_reviewed is False


@pytest.mark.parametrize("existing", [True, False])
def test_comparative_existing_quality_preserved(existing):

    original = _comparison_result(schema_valid=existing)

    updated = apply_comparative_quality_checks(
        original,
        [],
    )

    assert updated.schema_valid is existing


@pytest.mark.parametrize(
    "existing,status",
    [(True, "FAIL"), (False, "PASS")],
)
def test_comparative_quality_conflict_rejected(
    existing,
    status,
):

    original = _comparison_result(schema_valid=existing)

    with pytest.raises(ValueError):
        apply_comparative_quality_checks(
            original,
            [
                _quality_check(
                    "output_schema_validation",
                    status,
                )
            ],
        )


def test_comparative_skipped_quality_rejected():

    result = _comparison_result(
        outcome="skipped",
        skip_reason="not_applicable",
    )

    with pytest.raises(ValueError):
        apply_comparative_quality_checks(result, [])


def test_comparative_failed_outcome_preserved():

    result = _comparison_result(
        outcome="failed",
        failure_category="grounding",
    )

    updated = apply_comparative_quality_checks(
        result,
        [
            _quality_check("output_schema_validation"),
            _quality_check("diagnosis_reference_integrity", "FAIL"),
        ],
    )

    assert updated.outcome == "failed"
    assert updated.failure_category == "grounding"
    assert updated.schema_valid is True
    assert updated.grounding_valid is False


@pytest.mark.parametrize("result", [None, {}, [], True])
def test_comparative_invalid_quality_result(result):

    with pytest.raises(ValueError):
        apply_comparative_quality_checks(result, [])


def test_comparative_quality_sensitive_details_not_retained():

    assessment = normalize_comparative_quality_checks(
        "evidence",
        [
            {
                "name": "source_excerpt_grounding",
                "status": "PASS",
                "details": "PRIVATE_VALUE_CANARY",
            }
        ],
    )

    assert "PRIVATE_VALUE_CANARY" not in json.dumps(
        asdict(assessment)
    )


def test_comparative_real_check_builder_compatibility():

    checks = [
        _quality_backend.build_check(
            "output_schema_validation",
            True,
        ),
        _quality_backend.build_check(
            "source_excerpt_grounding",
            False,
        ),
        _quality_backend.build_check(
            "suspicious_instruction_detection",
            None,
        ),
    ]

    assessment = normalize_comparative_quality_checks(
        "evidence",
        checks,
    )

    assert assessment.schema_valid is True
    assert assessment.grounding_valid is False
    assert assessment.safety_valid is None

# Comparative reliability aggregation tests.

from evaluation.model_comparison import (
    ComparativeCheckSummary,
    summarize_comparative_reliability,
    compare_model_reliability,
)


def _reliability_summary(*results):

    return summarize_comparative_reliability(
        tuple(results),
        ComparativeEvaluationConfig(),
    )


def test_reliability_empty_collection():

    summary = _reliability_summary()

    assert summary.total == 0
    assert summary.attempted == 0
    assert summary.completion_rate is None
    assert summary.failure_rate is None
    assert summary.skip_rate is None
    assert summary.schema.pass_rate is None
    assert summary.schema.coverage is None
    assert summary.failure_categories == ()
    assert summary.skip_reasons == ()


def test_reliability_completed_execution():

    summary = _reliability_summary(
        _comparison_result(
            schema_valid=True,
            grounding_valid=True,
            safety_valid=True,
        )
    )

    assert summary.total == 1
    assert summary.completed == 1
    assert summary.attempted == 1
    assert summary.completion_rate == 1
    assert summary.failure_rate == 0
    assert summary.schema.pass_rate == 1
    assert summary.grounding.pass_rate == 1
    assert summary.safety.pass_rate == 1
    assert summary.combined_quality.pass_rate == 1


@pytest.mark.parametrize(
    "category",
    COMPARATIVE_FAILURE_CATEGORIES,
)
def test_reliability_failure_categories(category):

    summary = _reliability_summary(
        _comparison_result(
            outcome="failed",
            failure_category=category,
        )
    )

    assert summary.failed == 1
    assert summary.attempted == 1
    assert summary.completion_rate == 0
    assert summary.failure_rate == 1
    assert summary.failure_categories == ((category, 1),)


@pytest.mark.parametrize(
    "reason",
    COMPARATIVE_SKIP_REASONS,
)
def test_reliability_skipped_only(reason):

    summary = _reliability_summary(
        _comparison_result(
            outcome="skipped",
            skip_reason=reason,
        )
    )

    assert summary.total == 1
    assert summary.skipped == 1
    assert summary.attempted == 0
    assert summary.completion_rate is None
    assert summary.failure_rate is None
    assert summary.skip_rate == 1
    assert summary.schema.total == 0
    assert summary.skip_reasons == ((reason, 1),)


def test_reliability_mixed_outcomes():

    summary = _reliability_summary(
        _comparison_result(
            repetition=1,
            schema_valid=True,
        ),
        _comparison_result(
            repetition=2,
            outcome="failed",
            failure_category="timeout",
        ),
        _comparison_result(
            repetition=3,
            outcome="skipped",
            skip_reason="not_applicable",
        ),
    )

    assert summary.total == 3
    assert summary.completed == 1
    assert summary.failed == 1
    assert summary.skipped == 1
    assert summary.attempted == 2
    assert summary.completion_rate == 0.5
    assert summary.failure_rate == 0.5
    assert summary.skip_rate == pytest.approx(1 / 3)

    assert summary.schema.passed == 1
    assert summary.schema.failed == 0
    assert summary.schema.unavailable == 1
    assert summary.schema.pass_rate == 1
    assert summary.schema.coverage == 0.5


@pytest.mark.parametrize(
    "field,summary_field",
    [
        ("schema_valid", "schema"),
        ("grounding_valid", "grounding"),
        ("safety_valid", "safety"),
    ],
)
@pytest.mark.parametrize(
    "observations",
    list(product((True, False, None), repeat=3)),
)
def test_reliability_check_combinations(
    field,
    summary_field,
    observations,
):

    results = tuple(
        _comparison_result(
            repetition=index,
            **{field: value},
        )
        for index, value in enumerate(observations, 1)
    )

    summary = _reliability_summary(*results)

    metric = getattr(summary, summary_field)

    passed = sum(value is True for value in observations)
    failed = sum(value is False for value in observations)
    missing = sum(value is None for value in observations)

    assert metric.passed == passed
    assert metric.failed == failed
    assert metric.unavailable == missing
    assert metric.evaluated == passed + failed
    assert metric.total == 3

    if passed + failed:

        assert metric.pass_rate == pytest.approx(
            passed / (passed + failed)
        )

    else:

        assert metric.pass_rate is None

    assert metric.coverage == pytest.approx(
        (passed + failed) / 3
    )


def test_reliability_missing_not_success():

    summary = _reliability_summary(
        _comparison_result()
    )

    assert summary.completion_rate == 1
    assert summary.schema.pass_rate is None
    assert summary.schema.coverage == 0
    assert summary.grounding.pass_rate is None
    assert summary.safety.pass_rate is None
    assert summary.combined_quality.pass_rate is None


def test_reliability_failed_quality_preserved():

    summary = _reliability_summary(
        _comparison_result(
            outcome="failed",
            failure_category="grounding",
            schema_valid=True,
            grounding_valid=False,
        )
    )

    assert summary.failed == 1
    assert summary.schema.pass_rate == 1
    assert summary.grounding.pass_rate == 0
    assert summary.combined_quality.pass_rate == 0
    assert summary.safety.pass_rate is None


def test_reliability_combined_quality():

    summary = _reliability_summary(
        _comparison_result(
            repetition=1,
            schema_valid=True,
            grounding_valid=True,
            safety_valid=True,
        ),
        _comparison_result(
            repetition=2,
            schema_valid=True,
            grounding_valid=False,
        ),
        _comparison_result(
            repetition=3,
            schema_valid=True,
        ),
    )

    assert summary.combined_quality.passed == 1
    assert summary.combined_quality.failed == 1
    assert summary.combined_quality.unavailable == 1
    assert summary.combined_quality.pass_rate == 0.5


def test_reliability_duplicate_execution():

    result = _comparison_result()

    with pytest.raises(ValueError):
        _reliability_summary(result, result)


def test_reliability_duplicate_conflicting_execution():

    result = _comparison_result()

    changed = replace(
        result,
        outcome="failed",
        failure_category="timeout",
    )

    with pytest.raises(ValueError):
        _reliability_summary(result, changed)


@pytest.mark.parametrize(
    "results",
    [None, {}, [], True, "results"],
)
def test_reliability_invalid_collection(results):

    with pytest.raises(ValueError):
        summarize_comparative_reliability(
            results,
            ComparativeEvaluationConfig(),
        )


@pytest.mark.parametrize(
    "result",
    [None, {}, [], True],
)
def test_reliability_invalid_result(result):

    with pytest.raises(ValueError):
        _reliability_summary(result)


@pytest.mark.parametrize(
    "config",
    [None, {}, [], True],
)
def test_reliability_invalid_configuration(config):

    with pytest.raises(ValueError):
        summarize_comparative_reliability((), config)


def test_reliability_collection_limit():

    result = _comparison_result()

    with pytest.raises(ValueError):
        summarize_comparative_reliability(
            (result,) * 10001,
            ComparativeEvaluationConfig(),
        )


def test_reliability_excluded_agent():

    with pytest.raises(ValueError):
        summarize_comparative_reliability(
            (_comparison_result(agent="diagnosis"),),
            ComparativeEvaluationConfig(
                agents=("evidence",),
            ),
        )


def test_reliability_excluded_repetition():

    with pytest.raises(ValueError):
        _reliability_summary(
            _comparison_result(repetition=4)
        )


def test_reliability_failure_distribution():

    results = (
        _comparison_result(
            repetition=1,
            outcome="failed",
            failure_category="timeout",
        ),
        _comparison_result(
            repetition=2,
            outcome="failed",
            failure_category="connection",
        ),
        _comparison_result(
            repetition=3,
            outcome="failed",
            failure_category="timeout",
        ),
    )

    summary = _reliability_summary(*results)

    assert summary.failure_categories == (
        ("connection", 1),
        ("timeout", 2),
    )


def test_reliability_skip_distribution():

    results = (
        _comparison_result(
            repetition=1,
            outcome="skipped",
            skip_reason="deterministic_path",
        ),
        _comparison_result(
            repetition=2,
            outcome="skipped",
            skip_reason="deterministic_path",
        ),
    )

    summary = _reliability_summary(*results)

    assert summary.skip_reasons == (
        ("deterministic_path", 2),
    )


def test_reliability_group_breakdown():

    config = ComparativeEvaluationConfig()

    results = tuple(
        _comparison_result(
            agent=agent,
            model=model,
            schema_valid=True,
        )
        for agent in config.agents
        for model in config.models
    )

    breakdown = compare_model_reliability(
        results,
        config,
    )

    assert breakdown.overall.total == 6
    assert len(breakdown.by_agent) == 3
    assert len(breakdown.by_model) == 2
    assert len(breakdown.by_agent_model) == 6

    assert all(
        group.summary.total == 2
        for group in breakdown.by_agent
    )

    assert all(
        group.summary.total == 3
        for group in breakdown.by_model
    )

    assert all(
        group.summary.total == 1
        for group in breakdown.by_agent_model
    )


def test_reliability_empty_groups_preserved():

    breakdown = compare_model_reliability(
        (_comparison_result(),),
        ComparativeEvaluationConfig(),
    )

    assert len(breakdown.by_agent_model) == 6

    empty = [
        group
        for group in breakdown.by_agent_model
        if group.summary.total == 0
    ]

    assert len(empty) == 5

    assert all(
        group.summary.completion_rate is None
        for group in empty
    )


def test_reliability_model_isolation():

    results = (
        _comparison_result(
            model="qwen2.5:1.5b",
            outcome="failed",
            failure_category="timeout",
        ),
        _comparison_result(
            model="qwen2.5:3b",
            schema_valid=True,
        ),
    )

    breakdown = compare_model_reliability(
        results,
        ComparativeEvaluationConfig(),
    )

    groups = {
        group.model: group.summary
        for group in breakdown.by_model
    }

    assert groups["qwen2.5:1.5b"].failure_rate == 1
    assert groups["qwen2.5:3b"].completion_rate == 1
    assert groups["qwen2.5:1.5b"].schema.pass_rate is None
    assert groups["qwen2.5:3b"].schema.pass_rate == 1


def test_reliability_configured_agent_subset():

    config = ComparativeEvaluationConfig(
        agents=("evidence",),
    )

    breakdown = compare_model_reliability(
        (_comparison_result(agent="evidence"),),
        config,
    )

    assert len(breakdown.by_agent) == 1
    assert len(breakdown.by_model) == 2
    assert len(breakdown.by_agent_model) == 2


def test_reliability_group_totals_reconcile():

    results = (
        _comparison_result(agent="evidence"),
        _comparison_result(
            agent="diagnosis",
            outcome="failed",
            failure_category="timeout",
        ),
        _comparison_result(
            agent="remediation",
            outcome="skipped",
            skip_reason="not_applicable",
        ),
    )

    breakdown = compare_model_reliability(
        results,
        ComparativeEvaluationConfig(),
    )

    for groups in (
        breakdown.by_agent,
        breakdown.by_model,
        breakdown.by_agent_model,
    ):

        for field in (
            "total",
            "completed",
            "failed",
            "skipped",
            "attempted",
        ):

            assert sum(
                getattr(group.summary, field)
                for group in groups
            ) == getattr(breakdown.overall, field)


def test_reliability_semantic_score_not_inferred():

    result = _comparison_result(
        semantic_reviewed=True,
        semantic_score=1,
    )

    summary = _reliability_summary(result)

    assert summary.schema.pass_rate is None
    assert summary.grounding.pass_rate is None
    assert summary.safety.pass_rate is None


def test_reliability_serialization():

    breakdown = compare_model_reliability(
        (_comparison_result(),),
        ComparativeEvaluationConfig(),
    )

    serialized = json.dumps(
        asdict(breakdown),
        allow_nan=False,
    )

    assert json.loads(serialized)["overall"]["total"] == 1


def test_reliability_immutable():

    summary = _reliability_summary()

    with pytest.raises(FrozenInstanceError):
        summary.completed = 10

    with pytest.raises(FrozenInstanceError):
        summary.schema.passed = 10


def test_reliability_order_independence():

    results = (
        _comparison_result(repetition=1),
        _comparison_result(
            repetition=2,
            outcome="failed",
            failure_category="timeout",
        ),
    )

    assert _reliability_summary(
        *results
    ) == _reliability_summary(
        *reversed(results)
    )

# Comparative performance aggregation tests.

from evaluation.model_comparison import (
    ComparativePerformanceMetric,
    summarize_comparative_performance,
    compare_model_performance,
)


def _performance_summary(
    *results,
    completed_only=False,
):

    return summarize_comparative_performance(
        tuple(results),
        ComparativeEvaluationConfig(),
        completed_only=completed_only,
    )


_PERFORMANCE_FIELDS = (
    "elapsed_seconds",
    "input_tokens",
    "output_tokens",
    "generation_tokens_per_second",
    "memory_free_percent",
)


def test_comparative_performance_empty():

    summary = _performance_summary()

    assert summary.total == 0
    assert summary.attempted == 0

    for field in _PERFORMANCE_FIELDS + ("total_tokens",):

        metric = getattr(summary, field)

        assert metric.measured == 0
        assert metric.unavailable == 0
        assert metric.minimum is None
        assert metric.maximum is None
        assert metric.mean is None
        assert metric.median is None
        assert metric.p95 is None
        assert metric.coverage is None


@pytest.mark.parametrize("field", _PERFORMANCE_FIELDS)
def test_comparative_performance_single_measurement(field):

    summary = _performance_summary(
        _comparison_result(**{field: 10})
    )

    metric = getattr(summary, field)

    assert metric.measured == 1
    assert metric.unavailable == 0
    assert metric.minimum == 10
    assert metric.maximum == 10
    assert metric.mean == 10
    assert metric.median == 10
    assert metric.p95 == 10
    assert metric.coverage == 1


@pytest.mark.parametrize("field", _PERFORMANCE_FIELDS)
def test_comparative_performance_zero_preserved(field):

    summary = _performance_summary(
        _comparison_result(**{field: 0})
    )

    metric = getattr(summary, field)

    assert metric.measured == 1
    assert metric.minimum == 0
    assert metric.maximum == 0
    assert metric.mean == 0
    assert metric.median == 0
    assert metric.p95 == 0
    assert metric.coverage == 1


@pytest.mark.parametrize("field", _PERFORMANCE_FIELDS)
def test_comparative_performance_missing_preserved(field):

    summary = _performance_summary(
        _comparison_result()
    )

    metric = getattr(summary, field)

    assert metric.measured == 0
    assert metric.unavailable == 1
    assert metric.minimum is None
    assert metric.mean is None
    assert metric.median is None
    assert metric.p95 is None
    assert metric.coverage == 0


@pytest.mark.parametrize("field", _PERFORMANCE_FIELDS)
@pytest.mark.parametrize(
    "values",
    list(product((0, 10, None), repeat=3)),
)
def test_comparative_performance_measurement_combinations(
    field,
    values,
):

    results = tuple(
        _comparison_result(
            repetition=index,
            **{field: value},
        )
        for index, value in enumerate(values, 1)
    )

    metric = getattr(
        _performance_summary(*results),
        field,
    )

    observed = sorted(
        value for value in values
        if value is not None
    )

    assert metric.measured == len(observed)
    assert metric.unavailable == 3 - len(observed)
    assert metric.coverage == pytest.approx(
        len(observed) / 3
    )

    if observed:

        assert metric.minimum == min(observed)
        assert metric.maximum == max(observed)
        assert metric.mean == pytest.approx(
            sum(observed) / len(observed)
        )
        assert metric.p95 == max(observed)

    else:

        assert metric.minimum is None
        assert metric.maximum is None
        assert metric.mean is None
        assert metric.median is None
        assert metric.p95 is None


def test_comparative_performance_even_median():

    summary = _performance_summary(
        _comparison_result(
            repetition=1,
            elapsed_seconds=2,
        ),
        _comparison_result(
            repetition=2,
            elapsed_seconds=8,
        ),
    )

    assert summary.elapsed_seconds.median == 5
    assert summary.elapsed_seconds.mean == 5


def test_comparative_performance_odd_median():

    summary = _performance_summary(
        _comparison_result(
            repetition=1,
            elapsed_seconds=2,
        ),
        _comparison_result(
            repetition=2,
            elapsed_seconds=4,
        ),
        _comparison_result(
            repetition=3,
            elapsed_seconds=100,
        ),
    )

    assert summary.elapsed_seconds.median == 4


def test_comparative_performance_nearest_rank_p95():

    results = tuple(
        _comparison_result(
            case_id="performance_" + str(index),
            elapsed_seconds=index,
        )
        for index in range(1, 21)
    )

    summary = _performance_summary(*results)

    assert summary.elapsed_seconds.measured == 20
    assert summary.elapsed_seconds.p95 == 19
    assert summary.elapsed_seconds.maximum == 20
    assert summary.elapsed_seconds.median == 10.5


def test_comparative_performance_paired_tokens():

    summary = _performance_summary(
        _comparison_result(
            repetition=1,
            input_tokens=100,
            output_tokens=50,
        ),
        _comparison_result(
            repetition=2,
            input_tokens=200,
        ),
        _comparison_result(
            repetition=3,
            output_tokens=75,
        ),
    )

    assert summary.input_tokens.measured == 2
    assert summary.output_tokens.measured == 2

    assert summary.total_tokens.measured == 1
    assert summary.total_tokens.unavailable == 2
    assert summary.total_tokens.mean == 150
    assert summary.total_tokens.coverage == pytest.approx(
        1 / 3
    )


def test_comparative_performance_failed_cost_preserved():

    results = (
        _comparison_result(
            repetition=1,
            elapsed_seconds=5,
        ),
        _comparison_result(
            repetition=2,
            outcome="failed",
            failure_category="timeout",
            elapsed_seconds=100,
        ),
        _comparison_result(
            repetition=3,
            outcome="skipped",
            skip_reason="not_applicable",
        ),
    )

    summary = _performance_summary(*results)

    assert summary.total == 3
    assert summary.attempted == 2
    assert summary.completed == 1
    assert summary.failed == 1
    assert summary.skipped == 1

    assert summary.elapsed_seconds.measured == 2
    assert summary.elapsed_seconds.unavailable == 0
    assert summary.elapsed_seconds.mean == 52.5

    completed = _performance_summary(
        *results,
        completed_only=True,
    )

    assert completed.elapsed_seconds.measured == 1
    assert completed.elapsed_seconds.mean == 5
    assert completed.failed == 1


def test_comparative_performance_failed_only():

    result = _comparison_result(
        outcome="failed",
        failure_category="timeout",
        elapsed_seconds=120,
    )

    summary = _performance_summary(result)

    assert summary.elapsed_seconds.mean == 120

    completed = _performance_summary(
        result,
        completed_only=True,
    )

    assert completed.elapsed_seconds.total == 0
    assert completed.elapsed_seconds.coverage is None
    assert completed.elapsed_seconds.mean is None


def test_comparative_performance_skipped_only():

    summary = _performance_summary(
        _comparison_result(
            outcome="skipped",
            skip_reason="deterministic_path",
        )
    )

    assert summary.skipped == 1
    assert summary.attempted == 0
    assert summary.elapsed_seconds.total == 0
    assert summary.elapsed_seconds.coverage is None


@pytest.mark.parametrize(
    "selection",
    [None, 0, 1, "true", [], {}],
)
def test_comparative_performance_invalid_selection(selection):

    with pytest.raises(ValueError):
        _performance_summary(
            completed_only=selection,
        )


@pytest.mark.parametrize(
    "results",
    [None, [], {}, True],
)
def test_comparative_performance_invalid_collection(results):

    with pytest.raises(ValueError):
        summarize_comparative_performance(
            results,
            ComparativeEvaluationConfig(),
        )


def test_comparative_performance_duplicate_rejected():

    result = _comparison_result()

    with pytest.raises(ValueError):
        _performance_summary(result, result)


def test_comparative_performance_invalid_config():

    with pytest.raises(ValueError):
        summarize_comparative_performance(
            (),
            None,
        )


def test_comparative_performance_configuration_membership():

    with pytest.raises(ValueError):
        summarize_comparative_performance(
            (_comparison_result(repetition=4),),
            ComparativeEvaluationConfig(),
        )


def test_comparative_performance_group_coverage():

    config = ComparativeEvaluationConfig()

    results = tuple(
        _comparison_result(
            agent=agent,
            model=model,
            elapsed_seconds=10,
        )
        for agent in config.agents
        for model in config.models
    )

    breakdown = compare_model_performance(
        results,
        config,
    )

    assert breakdown.overall.all_attempts.total == 6
    assert len(breakdown.by_agent) == 3
    assert len(breakdown.by_model) == 2
    assert len(breakdown.by_agent_model) == 6

    for groups in (
        breakdown.by_agent,
        breakdown.by_model,
        breakdown.by_agent_model,
    ):

        assert sum(
            group.all_attempts.elapsed_seconds.measured
            for group in groups
        ) == 6


def test_comparative_performance_model_isolation():

    results = (
        _comparison_result(
            model="qwen2.5:1.5b",
            elapsed_seconds=3,
            generation_tokens_per_second=40,
        ),
        _comparison_result(
            model="qwen2.5:3b",
            elapsed_seconds=8,
            generation_tokens_per_second=20,
        ),
    )

    breakdown = compare_model_performance(
        results,
        ComparativeEvaluationConfig(),
    )

    groups = {
        group.model: group.all_attempts
        for group in breakdown.by_model
    }

    assert groups[
        "qwen2.5:1.5b"
    ].elapsed_seconds.mean == 3

    assert groups[
        "qwen2.5:3b"
    ].elapsed_seconds.mean == 8

    assert groups[
        "qwen2.5:1.5b"
    ].generation_tokens_per_second.mean == 40


def test_comparative_performance_empty_groups():

    breakdown = compare_model_performance(
        (_comparison_result(),),
        ComparativeEvaluationConfig(),
    )

    empty = [
        group
        for group in breakdown.by_agent_model
        if group.all_attempts.total == 0
    ]

    assert len(empty) == 5

    assert all(
        group.all_attempts.elapsed_seconds.mean is None
        for group in empty
    )


def test_comparative_performance_configured_subset():

    config = ComparativeEvaluationConfig(
        agents=("evidence",),
    )

    breakdown = compare_model_performance(
        (_comparison_result(agent="evidence"),),
        config,
    )

    assert len(breakdown.by_agent) == 1
    assert len(breakdown.by_model) == 2
    assert len(breakdown.by_agent_model) == 2


def test_comparative_performance_throughput_not_inferred():

    summary = _performance_summary(
        _comparison_result(
            output_tokens=100,
            elapsed_seconds=2,
        )
    )

    assert summary.generation_tokens_per_second.mean is None


def test_comparative_performance_memory_not_inferred():

    summary = _performance_summary(
        _comparison_result()
    )

    assert summary.memory_free_percent.mean is None


def test_comparative_performance_maximum_token_bounds():

    result = _comparison_result(
        input_tokens=2**63 - 1,
        output_tokens=2**63 - 1,
    )

    summary = _performance_summary(result)

    assert summary.total_tokens.minimum == (
        2 * (2**63 - 1)
    )

    assert summary.total_tokens.maximum == (
        2 * (2**63 - 1)
    )


def test_comparative_performance_order_independence():

    results = (
        _comparison_result(
            repetition=1,
            elapsed_seconds=3,
        ),
        _comparison_result(
            repetition=2,
            elapsed_seconds=7,
        ),
    )

    assert _performance_summary(
        *results
    ) == _performance_summary(
        *reversed(results)
    )


def test_comparative_performance_serialization():

    breakdown = compare_model_performance(
        (_comparison_result(elapsed_seconds=5),),
        ComparativeEvaluationConfig(),
    )

    serialized = json.dumps(
        asdict(breakdown),
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert restored[
        "overall"
    ][
        "all_attempts"
    ][
        "elapsed_seconds"
    ][
        "median"
    ] == 5


def test_comparative_performance_immutable():

    summary = _performance_summary()

    with pytest.raises(FrozenInstanceError):
        summary.total = 1

    with pytest.raises(FrozenInstanceError):
        summary.elapsed_seconds.measured = 1


def test_comparative_performance_semantics_not_inferred():

    result = _comparison_result(
        semantic_reviewed=True,
        semantic_score=1,
    )

    summary = _performance_summary(result)

    assert summary.elapsed_seconds.mean is None
    assert summary.generation_tokens_per_second.mean is None

# Comparative runtime measurement integration tests.

from types import SimpleNamespace as _RuntimeNamespace

from evaluation.model_comparison import (
    apply_comparative_runtime_measurements,
)

from src.llm_client import (
    InvestigationPerformanceReport,
    InvestigationPerformanceSummary,
)


def _comparison_runtime_report(
    *,
    agent="diagnosis",
    model="qwen2.5:3b",
    complete=True,
    dropped=0,
    invalid=0,
    requests=1,
    measured=1,
    elapsed_ns=5_000_000_000,
    attribution=True,
    group_count=1,
    group_requests=None,
    timing_available=True,
    resources_available=True,
    input_tokens=100,
    output_tokens=50,
    throughput=25.0,
    memory=65,
):

    def metric(total):

        return _RuntimeNamespace(
            total=total,
            measured_requests=measured,
            missing_requests=requests - measured,
        )

    timing = _RuntimeNamespace(
        input_tokens=metric(input_tokens),
        output_tokens=metric(output_tokens),
        generation_paired_requests=measured,
        generation_tokens_per_second=throughput,
    )

    resources = _RuntimeNamespace(
        memory_free_percent=_RuntimeNamespace(
            minimum=memory,
            measured_requests=measured,
            missing_requests=requests - measured,
        )
    )

    group = _RuntimeNamespace(
        agent=agent,
        model=model,
        summary=_RuntimeNamespace(
            total_requests=(
                requests
                if group_requests is None
                else group_requests
            )
        ),
    )

    breakdown = (
        _RuntimeNamespace(
            by_agent_model=(group,) * group_count
        )
        if attribution
        else None
    )

    summary = InvestigationPerformanceSummary(
        total_requests=requests,
        completed_requests=requests,
        dropped_records=dropped,
        invalid_records=invalid,
        collection_complete=complete,
        token_timing=timing if timing_available else None,
        resources=resources if resources_available else None,
        breakdown=breakdown,
    )

    return InvestigationPerformanceReport(
        outcome="completed",
        elapsed_ns=elapsed_ns,
        summary=summary,
    )


def test_comparative_runtime_measurement_transfer():

    original = _comparison_result()

    updated = apply_comparative_runtime_measurements(
        original,
        _comparison_runtime_report(),
    )

    assert updated.elapsed_seconds == 5
    assert updated.input_tokens == 100
    assert updated.output_tokens == 50
    assert updated.total_tokens == 150
    assert updated.generation_tokens_per_second == 25
    assert updated.memory_free_percent == 65

    assert original.elapsed_seconds is None
    assert original.input_tokens is None
    assert updated.identity == original.identity


@pytest.mark.parametrize("agent", COMPARATIVE_AGENTS)
@pytest.mark.parametrize("model", COMPARATIVE_MODELS)
def test_comparative_runtime_attribution(agent, model):

    result = _comparison_result(
        agent=agent,
        model=model,
    )

    updated = apply_comparative_runtime_measurements(
        result,
        _comparison_runtime_report(
            agent=agent,
            model=model,
        ),
    )

    assert updated.identity == result.identity
    assert updated.elapsed_seconds == 5


@pytest.mark.parametrize(
    "overrides",
    [
        {"complete": False},
        {"dropped": 1},
        {"invalid": 1},
        {"requests": 0, "measured": 0},
        {"attribution": False},
        {"group_count": 0},
        {"group_count": 2},
        {"group_requests": 2},
        {"agent": "evidence"},
        {"model": "qwen2.5:1.5b"},
        {"agent": None},
        {"model": None},
    ],
)
def test_comparative_runtime_invalid_collection(overrides):

    with pytest.raises(ValueError):
        apply_comparative_runtime_measurements(
            _comparison_result(),
            _comparison_runtime_report(**overrides),
        )


def test_comparative_runtime_partial_measurements():

    updated = apply_comparative_runtime_measurements(
        _comparison_result(),
        _comparison_runtime_report(
            requests=2,
            measured=1,
        ),
    )

    assert updated.elapsed_seconds == 5
    assert updated.input_tokens is None
    assert updated.output_tokens is None
    assert updated.total_tokens is None
    assert updated.generation_tokens_per_second is None
    assert updated.memory_free_percent is None


def test_comparative_runtime_missing_measurements():

    updated = apply_comparative_runtime_measurements(
        _comparison_result(),
        _comparison_runtime_report(
            elapsed_ns=None,
            timing_available=False,
            resources_available=False,
        ),
    )

    assert updated.elapsed_seconds is None
    assert updated.input_tokens is None
    assert updated.output_tokens is None
    assert updated.generation_tokens_per_second is None
    assert updated.memory_free_percent is None


def test_comparative_runtime_zero_measurements():

    updated = apply_comparative_runtime_measurements(
        _comparison_result(),
        _comparison_runtime_report(
            elapsed_ns=0,
            input_tokens=0,
            output_tokens=0,
            throughput=0,
            memory=0,
        ),
    )

    assert updated.elapsed_seconds == 0
    assert updated.input_tokens == 0
    assert updated.output_tokens == 0
    assert updated.generation_tokens_per_second == 0
    assert updated.memory_free_percent == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("elapsed_seconds", 10),
        ("input_tokens", 200),
        ("output_tokens", 100),
        ("generation_tokens_per_second", 50),
        ("memory_free_percent", 80),
    ],
)
def test_comparative_runtime_conflicting_measurement(
    field,
    value,
):

    result = _comparison_result(**{field: value})

    with pytest.raises(ValueError):
        apply_comparative_runtime_measurements(
            result,
            _comparison_runtime_report(),
        )


def test_comparative_runtime_matching_measurements():

    result = _comparison_result(
        elapsed_seconds=5,
        input_tokens=100,
        output_tokens=50,
        generation_tokens_per_second=25,
        memory_free_percent=65,
    )

    assert apply_comparative_runtime_measurements(
        result,
        _comparison_runtime_report(),
    ) == result


def test_comparative_runtime_existing_measurements_preserved():

    result = _comparison_result(
        input_tokens=100,
        output_tokens=50,
        memory_free_percent=65,
    )

    updated = apply_comparative_runtime_measurements(
        result,
        _comparison_runtime_report(
            timing_available=False,
            resources_available=False,
        ),
    )

    assert updated.input_tokens == 100
    assert updated.output_tokens == 50
    assert updated.memory_free_percent == 65


def test_comparative_runtime_quality_preserved():

    result = _comparison_result(
        schema_valid=True,
        grounding_valid=False,
        safety_valid=None,
        semantic_reviewed=True,
        semantic_score=0.75,
    )

    updated = apply_comparative_runtime_measurements(
        result,
        _comparison_runtime_report(),
    )

    assert updated.schema_valid is True
    assert updated.grounding_valid is False
    assert updated.safety_valid is None
    assert updated.semantic_reviewed is True
    assert updated.semantic_score == 0.75


def test_comparative_runtime_failed_execution():

    result = _comparison_result(
        outcome="failed",
        failure_category="grounding",
    )

    updated = apply_comparative_runtime_measurements(
        result,
        _comparison_runtime_report(),
    )

    assert updated.outcome == "failed"
    assert updated.failure_category == "grounding"
    assert updated.elapsed_seconds == 5


def test_comparative_runtime_skipped_rejected():

    result = _comparison_result(
        outcome="skipped",
        skip_reason="not_applicable",
    )

    with pytest.raises(ValueError):
        apply_comparative_runtime_measurements(
            result,
            _comparison_runtime_report(),
        )


@pytest.mark.parametrize("report", [None, {}, [], True])
def test_comparative_runtime_invalid_report(report):

    with pytest.raises(ValueError):
        apply_comparative_runtime_measurements(
            _comparison_result(),
            report,
        )


@pytest.mark.parametrize("result", [None, {}, [], True])
def test_comparative_runtime_invalid_result(result):

    with pytest.raises(ValueError):
        apply_comparative_runtime_measurements(
            result,
            _comparison_runtime_report(),
        )


def test_comparative_runtime_missing_summary():

    report = InvestigationPerformanceReport(
        outcome="failed",
        elapsed_ns=None,
        summary=None,
    )

    with pytest.raises(ValueError):
        apply_comparative_runtime_measurements(
            _comparison_result(),
            report,
        )


def test_comparative_runtime_aggregation_integration():

    result = apply_comparative_runtime_measurements(
        _comparison_result(),
        _comparison_runtime_report(),
    )

    summary = summarize_comparative_performance(
        (result,),
        ComparativeEvaluationConfig(),
    )

    assert summary.elapsed_seconds.median == 5
    assert summary.input_tokens.mean == 100
    assert summary.output_tokens.mean == 50
    assert summary.total_tokens.mean == 150
    assert summary.generation_tokens_per_second.mean == 25
    assert summary.memory_free_percent.minimum == 65


def test_comparative_runtime_serialization():

    result = apply_comparative_runtime_measurements(
        _comparison_result(),
        _comparison_runtime_report(),
    )

    restored = json.loads(
        json.dumps(asdict(result), allow_nan=False)
    )

    assert restored["elapsed_seconds"] == 5
    assert restored["input_tokens"] == 100
    assert restored["memory_free_percent"] == 65

# Controlled comparative execution planning tests.

from evaluation.model_comparison import (
    ComparativeExecutionTask,
    build_comparative_execution_plan,
    assess_comparative_execution_coverage,
)


def _execution_plan(
    cases=(("incident_001", "diagnosis"),),
    config=None,
):

    if config is None:
        config = ComparativeEvaluationConfig()

    return build_comparative_execution_plan(
        cases,
        config,
    )


def _planned_result(task, **overrides):

    fields = {
        "case_id": task.case_id,
        "agent": task.agent,
        "model": task.model,
        "repetition": task.repetition,
        "outcome": "completed",
    }

    fields.update(overrides)

    return ComparativeEvaluationResult(**fields)


def test_comparative_plan_default():

    plan = _execution_plan()

    assert len(plan) == 6
    assert len({task.identity for task in plan}) == 6

    assert tuple(task.model for task in plan) == (
        "qwen2.5:1.5b",
        "qwen2.5:3b",
        "qwen2.5:3b",
        "qwen2.5:1.5b",
        "qwen2.5:1.5b",
        "qwen2.5:3b",
    )

    assert tuple(task.repetition for task in plan) == (
        1, 1, 2, 2, 3, 3,
    )


@pytest.mark.parametrize("repetitions", range(1, 11))
@pytest.mark.parametrize("agent", COMPARATIVE_AGENTS)
def test_comparative_plan_pairing(agent, repetitions):

    config = ComparativeEvaluationConfig(
        repetitions=repetitions,
    )

    plan = _execution_plan(
        (("case_001", agent),),
        config,
    )

    assert len(plan) == repetitions * 2

    for index in range(0, len(plan), 2):

        first, second = plan[index:index + 2]

        assert first.case_id == second.case_id
        assert first.agent == second.agent
        assert first.repetition == second.repetition
        assert first.model != second.model

        assert {first.model, second.model} == set(
            config.models
        )


def test_comparative_plan_alternates_case_order():

    plan = _execution_plan(
        (
            ("case_001", "evidence"),
            ("case_002", "diagnosis"),
        )
    )

    assert len(plan) == 12
    assert plan[0].model != plan[6].model
    assert plan[2].model != plan[8].model


def test_comparative_plan_reversed_model_configuration():

    config = ComparativeEvaluationConfig(
        models=tuple(reversed(COMPARATIVE_MODELS)),
    )

    plan = _execution_plan(config=config)

    assert plan[0].model == config.models[0]
    assert plan[1].model == config.models[1]


def test_comparative_plan_deterministic():

    assert _execution_plan() == _execution_plan()


def test_comparative_plan_all_agents():

    cases = tuple(
        ("case_" + agent, agent)
        for agent in COMPARATIVE_AGENTS
    )

    plan = _execution_plan(cases)

    assert len(plan) == 18
    assert {task.agent for task in plan} == set(
        COMPARATIVE_AGENTS
    )


@pytest.mark.parametrize(
    "cases",
    [
        None,
        [],
        {},
        True,
        (),
        (None,),
        (("case_001",),),
        (("case_001", "diagnosis", "extra"),),
        (("", "diagnosis"),),
        (("bad case", "diagnosis"),),
        ((True, "diagnosis"),),
        (("case_001", []),),
        (("case_001", "unknown"),),
    ],
)
def test_comparative_plan_invalid_cases(cases):

    with pytest.raises(ValueError):
        _execution_plan(cases)


def test_comparative_plan_duplicate_case():

    with pytest.raises(ValueError):
        _execution_plan(
            (
                ("case_001", "diagnosis"),
                ("case_001", "diagnosis"),
            )
        )


def test_comparative_plan_excluded_agent():

    config = ComparativeEvaluationConfig(
        agents=("evidence",),
    )

    with pytest.raises(ValueError):
        _execution_plan(config=config)


def test_comparative_plan_invalid_configuration():

    with pytest.raises(ValueError):
        build_comparative_execution_plan(
            (("case_001", "diagnosis"),),
            None,
        )


def test_comparative_plan_collection_limit():

    cases = tuple(
        ("case_" + str(index), "diagnosis")
        for index in range(1667)
    )

    with pytest.raises(ValueError):
        _execution_plan(cases)


def test_comparative_task_immutable():

    task = _execution_plan()[0]

    with pytest.raises(FrozenInstanceError):
        task.model = "unknown"


def test_comparative_task_invalid_identity():

    with pytest.raises(ValueError):
        ComparativeExecutionTask(
            case_id="case_001",
            agent="diagnosis",
            model="unknown",
            repetition=1,
        )


def test_comparative_execution_complete_coverage():

    config = ComparativeEvaluationConfig()
    plan = _execution_plan()

    results = tuple(
        _planned_result(task)
        for task in plan
    )

    coverage = assess_comparative_execution_coverage(
        plan,
        results,
        config,
    )

    assert coverage.planned == 6
    assert coverage.recorded == 6
    assert coverage.attempted == 6
    assert coverage.skipped == 0
    assert coverage.missing == 0
    assert coverage.complete is True
    assert coverage.recording_coverage == 1
    assert coverage.attempt_coverage == 1


def test_comparative_execution_partial_coverage():

    plan = _execution_plan()

    results = tuple(
        _planned_result(task)
        for task in plan[:3]
    )

    coverage = assess_comparative_execution_coverage(
        plan,
        results,
        ComparativeEvaluationConfig(),
    )

    assert coverage.complete is False
    assert coverage.missing == 3
    assert coverage.recording_coverage == 0.5
    assert coverage.attempt_coverage == 0.5

    assert coverage.missing_identities == tuple(
        task.identity for task in plan[3:]
    )


def test_comparative_execution_no_results():

    plan = _execution_plan()

    coverage = assess_comparative_execution_coverage(
        plan,
        (),
        ComparativeEvaluationConfig(),
    )

    assert coverage.missing == len(plan)
    assert coverage.recording_coverage == 0
    assert coverage.attempt_coverage == 0
    assert coverage.complete is False


def test_comparative_execution_skipped_coverage():

    plan = _execution_plan()

    results = tuple(
        _planned_result(
            task,
            outcome="skipped",
            skip_reason="deterministic_path",
        )
        for task in plan
    )

    coverage = assess_comparative_execution_coverage(
        plan,
        results,
        ComparativeEvaluationConfig(),
    )

    assert coverage.complete is True
    assert coverage.recording_coverage == 1
    assert coverage.attempt_coverage == 0
    assert coverage.skipped == 6


def test_comparative_execution_failed_attempt():

    plan = _execution_plan()

    results = (
        _planned_result(
            plan[0],
            outcome="failed",
            failure_category="timeout",
        ),
    )

    coverage = assess_comparative_execution_coverage(
        plan,
        results,
        ComparativeEvaluationConfig(),
    )

    assert coverage.attempted == 1
    assert coverage.recorded == 1
    assert coverage.missing == 5


def test_comparative_execution_duplicate_result():

    plan = _execution_plan()
    result = _planned_result(plan[0])

    with pytest.raises(ValueError):
        assess_comparative_execution_coverage(
            plan,
            (result, result),
            ComparativeEvaluationConfig(),
        )


def test_comparative_execution_unexpected_result():

    plan = _execution_plan()

    result = _comparison_result(
        case_id="unexpected_case",
    )

    with pytest.raises(ValueError):
        assess_comparative_execution_coverage(
            plan,
            (result,),
            ComparativeEvaluationConfig(),
        )


@pytest.mark.parametrize(
    "plan",
    [None, [], {}, True, (), (None,)],
)
def test_comparative_execution_invalid_plan(plan):

    with pytest.raises(ValueError):
        assess_comparative_execution_coverage(
            plan,
            (),
            ComparativeEvaluationConfig(),
        )


def test_comparative_execution_duplicate_plan():

    plan = _execution_plan()

    with pytest.raises(ValueError):
        assess_comparative_execution_coverage(
            plan + (plan[0],),
            (),
            ComparativeEvaluationConfig(),
        )


def test_comparative_execution_incomplete_plan():

    plan = _execution_plan()

    with pytest.raises(ValueError):
        assess_comparative_execution_coverage(
            plan[:-1],
            (),
            ComparativeEvaluationConfig(),
        )


def test_comparative_execution_reordered_plan():

    plan = _execution_plan()

    with pytest.raises(ValueError):
        assess_comparative_execution_coverage(
            tuple(reversed(plan)),
            (),
            ComparativeEvaluationConfig(),
        )


def test_comparative_execution_configuration_mismatch():

    plan = _execution_plan()

    with pytest.raises(ValueError):
        assess_comparative_execution_coverage(
            plan,
            (),
            ComparativeEvaluationConfig(repetitions=2),
        )


def test_comparative_execution_result_order_independence():

    plan = _execution_plan()

    results = tuple(
        _planned_result(task)
        for task in plan
    )

    config = ComparativeEvaluationConfig()

    assert assess_comparative_execution_coverage(
        plan,
        results,
        config,
    ) == assess_comparative_execution_coverage(
        plan,
        tuple(reversed(results)),
        config,
    )


def test_comparative_execution_coverage_serialization():

    plan = _execution_plan()

    coverage = assess_comparative_execution_coverage(
        plan,
        (),
        ComparativeEvaluationConfig(),
    )

    restored = json.loads(
        json.dumps(asdict(coverage), allow_nan=False)
    )

    assert restored["planned"] == 6
    assert restored["missing"] == 6


def test_comparative_execution_coverage_immutable():

    coverage = assess_comparative_execution_coverage(
        _execution_plan(),
        (),
        ComparativeEvaluationConfig(),
    )

    with pytest.raises(FrozenInstanceError):
        coverage.recorded = 6

# Controlled single-case benchmark integration tests.

from evaluation import model_comparison as _execution_module

from evaluation.model_comparison import (
    execute_comparative_case,
)


def _single_case_fixture():

    task = _execution_plan()[0]

    case = {
        "case_id": task.case_id,
        "agent": task.agent,
        "category": "synthetic",
        "input": {},
        "expected": {},
    }

    return task, case


def _install_comparative_runner(
    monkeypatch,
    *,
    overrides=None,
    error=None,
):

    captured = {}

    class FakeClient:

        def __init__(self, **kwargs):

            captured["configuration"] = kwargs
            self.model = kwargs["model"]

    def fake_execute(case, client, repetition):

        captured["deadline"] = (
            _execution_module._comparison_deadline.get()
        )

        captured["case"] = case

        if error is not None:
            raise error

        result = {
            "case_id": case["case_id"],
            "agent": case["agent"],
            "model": client.model,
            "repetition": repetition,
            "success": True,
            "output_schema_valid": True,
            "output": {},
            "expected": case["expected"],
            "error_type": None,
            "model_calls": 0,
        }

        if overrides:
            result.update(overrides)

        return result

    monkeypatch.setattr(
        _execution_module._comparison_benchmark,
        "BenchmarkOllamaClient",
        FakeClient,
    )

    monkeypatch.setattr(
        _execution_module._comparison_benchmark,
        "execute_case",
        fake_execute,
    )

    return captured


def test_controlled_case_client_configuration(monkeypatch):

    captured = _install_comparative_runner(monkeypatch)
    task, case = _single_case_fixture()

    execution = execute_comparative_case(
        task,
        case,
        ComparativeEvaluationConfig(),
    )

    assert captured["configuration"] == {
        "model": task.model,
        "timeout": 120,
        "max_retries": 0,
        "num_ctx": 8192,
        "num_predict": 768,
    }

    assert execution.result.identity == task.identity
    assert execution.result.outcome == "completed"
    assert execution.result.schema_valid is True
    assert execution.result.semantic_score is None
    assert execution.runtime_status == "no_model_requests"


def test_controlled_case_input_isolation(monkeypatch):

    captured = _install_comparative_runner(monkeypatch)
    task, case = _single_case_fixture()

    execute_comparative_case(
        task,
        case,
        ComparativeEvaluationConfig(),
    )

    assert captured["case"] == case
    assert captured["case"] is not case
    assert captured["case"]["input"] is not case["input"]
    assert captured["case"]["expected"] is not case["expected"]


@pytest.mark.parametrize(
    "error_type,category",
    [
        ("TimeoutError", "timeout"),
        ("LLMAdmissionError", "admission"),
        ("LLMConnectionError", "connection"),
        ("StructuredResponseError", "structured_response"),
        ("ValidationError", "structured_response"),
        ("ValueError", "execution"),
        ("RuntimeError", "execution"),
        ("UnknownError", "execution"),
    ],
)
def test_controlled_case_failure_mapping(
    monkeypatch,
    error_type,
    category,
):

    _install_comparative_runner(
        monkeypatch,
        overrides={
            "success": False,
            "output_schema_valid": False,
            "output": None,
            "error_type": error_type,
        },
    )

    task, case = _single_case_fixture()

    execution = execute_comparative_case(
        task,
        case,
        ComparativeEvaluationConfig(),
    )

    assert execution.result.outcome == "failed"
    assert execution.result.failure_category == category
    assert execution.result.schema_valid is None
    assert execution.result.grounding_valid is None
    assert execution.result.safety_valid is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"case_id": "unexpected_case"},
        {"agent": "evidence"},
        {"model": "unknown"},
        {"repetition": 99},
        {"expected": {"unexpected": True}},
        {"success": "true"},
        {"model_calls": True},
        {"model_calls": -1},
        {"output_schema_valid": False},
        {"output": None},
    ],
)
def test_controlled_case_invalid_result(
    monkeypatch,
    overrides,
):

    _install_comparative_runner(
        monkeypatch,
        overrides=overrides,
    )

    task, case = _single_case_fixture()

    with pytest.raises(ValueError):

        execute_comparative_case(
            task,
            case,
            ComparativeEvaluationConfig(),
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"case_id": "wrong_case"},
        {"agent": "evidence"},
        {"expected": None},
        {"input": []},
        {"category": None},
    ],
)
def test_controlled_case_invalid_input(
    monkeypatch,
    overrides,
):

    captured = _install_comparative_runner(monkeypatch)

    task, case = _single_case_fixture()
    case.update(overrides)

    with pytest.raises(ValueError):

        execute_comparative_case(
            task,
            case,
            ComparativeEvaluationConfig(),
        )

    assert "configuration" not in captured


def test_controlled_case_deadline_restoration(monkeypatch):

    captured = _install_comparative_runner(monkeypatch)
    task, case = _single_case_fixture()

    context = _execution_module._comparison_deadline
    previous = context.get()

    execute_comparative_case(
        task,
        case,
        ComparativeEvaluationConfig(),
    )

    assert captured["deadline"] is not None
    assert context.get() == previous


def test_controlled_case_nested_deadline(monkeypatch):

    captured = _install_comparative_runner(monkeypatch)
    task, case = _single_case_fixture()

    context = _execution_module._comparison_deadline

    outer_deadline = (
        _execution_module._comparison_clock() + 30
    )

    token = context.set(outer_deadline)

    try:

        execute_comparative_case(
            task,
            case,
            ComparativeEvaluationConfig(),
        )

        assert captured["deadline"] == outer_deadline
        assert context.get() == outer_deadline

    finally:

        context.reset(token)


def test_controlled_case_expired_deadline(monkeypatch):

    captured = _install_comparative_runner(monkeypatch)
    task, case = _single_case_fixture()

    context = _execution_module._comparison_deadline

    token = context.set(
        _execution_module._comparison_clock() - 1
    )

    try:

        with pytest.raises(TimeoutError):

            execute_comparative_case(
                task,
                case,
                ComparativeEvaluationConfig(),
            )

        assert "case" not in captured

    finally:

        context.reset(token)


def test_controlled_case_exception_restoration(monkeypatch):

    _install_comparative_runner(
        monkeypatch,
        error=RuntimeError("Synthetic failure"),
    )

    task, case = _single_case_fixture()

    context = _execution_module._comparison_deadline
    previous = context.get()

    with pytest.raises(RuntimeError):

        execute_comparative_case(
            task,
            case,
            ComparativeEvaluationConfig(),
        )

    assert context.get() == previous


def test_controlled_case_late_completion(monkeypatch):

    _install_comparative_runner(monkeypatch)

    clock_values = iter((100.0, 101.0, 221.0))

    monkeypatch.setattr(
        _execution_module,
        "_comparison_clock",
        lambda: next(clock_values),
    )

    task, case = _single_case_fixture()

    execution = execute_comparative_case(
        task,
        case,
        ComparativeEvaluationConfig(),
    )

    assert execution.result.outcome == "failed"
    assert execution.result.failure_category == "timeout"


def test_controlled_case_runtime_count_mismatch(monkeypatch):

    _install_comparative_runner(
        monkeypatch,
        overrides={"model_calls": 1},
    )

    task, case = _single_case_fixture()

    execution = execute_comparative_case(
        task,
        case,
        ComparativeEvaluationConfig(),
    )

    assert execution.runtime_status == "request_count_mismatch"
    assert execution.result.input_tokens is None
    assert execution.result.output_tokens is None


@pytest.mark.parametrize(
    "configuration",
    [
        {"temperature": 0.5},
        {"seed": 100},
    ],
)
def test_controlled_case_unsupported_settings(
    monkeypatch,
    configuration,
):

    captured = _install_comparative_runner(monkeypatch)
    task, case = _single_case_fixture()

    with pytest.raises(ValueError):

        execute_comparative_case(
            task,
            case,
            ComparativeEvaluationConfig(**configuration),
        )

    assert "configuration" not in captured


def test_controlled_case_result_serialization(monkeypatch):

    _install_comparative_runner(monkeypatch)

    task, case = _single_case_fixture()

    execution = execute_comparative_case(
        task,
        case,
        ComparativeEvaluationConfig(),
    )

    restored = json.loads(
        json.dumps(
            asdict(execution.result),
            allow_nan=False,
        )
    )

    assert restored["case_id"] == task.case_id
    assert restored["model"] == task.model
    assert restored["semantic_reviewed"] is False

# Controlled comparative quality integration tests.

from evaluation.model_comparison import (
    ComparativeCaseExecution,
    evaluate_comparative_execution_quality,
    execute_comparative_case_with_quality,
)


def _quality_execution_fixture(
    selected_agent="diagnosis",
    **overrides,
):

    agent = selected_agent
    result = _comparison_result(agent=agent)

    case = {
        "case_id": result.case_id,
        "agent": agent,
        "category": "synthetic",
        "input": {},
        "expected": {},
    }

    raw = {
        "case_id": result.case_id,
        "agent": agent,
        "model": result.model,
        "repetition": result.repetition,
        "expected": {},
        "success": True,
        "output": {},
    }

    raw.update(overrides)

    execution = ComparativeCaseExecution(
        result=result,
        benchmark_result=raw,
        runtime_status="integrated",
    )

    return execution, case


def _install_quality_execution_backend(
    monkeypatch,
    agent,
    checks,
    *,
    invalid_output=False,
):

    captured = {}

    class InputSchema:

        @classmethod
        def model_validate(cls, value):

            captured["input"] = value
            return value

    class OutputSchema:

        @classmethod
        def model_validate(cls, value):

            captured["output"] = value

            if invalid_output:
                raise ValueError("Synthetic invalid output.")

            return value

    def evaluate(agent_name, agent_input, output, expected):

        captured["agent"] = agent_name
        captured["expected"] = expected

        return checks

    monkeypatch.setitem(
        _execution_module._benchmark_quality.AGENT_REGISTRY,
        agent,
        (object, InputSchema, OutputSchema),
    )

    monkeypatch.setattr(
        _execution_module,
        "evaluate_comparative_agent_quality",
        evaluate,
    )

    return captured


_QUALITY_GROUNDING_NAMES = {
    "evidence": "source_excerpt_grounding",
    "diagnosis": "diagnosis_reference_integrity",
    "remediation": "remediation_reference_integrity",
}


@pytest.mark.parametrize("agent", COMPARATIVE_AGENTS)
@pytest.mark.parametrize("status", [True, False, None])
def test_execution_quality_grounding(
    monkeypatch,
    agent,
    status,
):

    checks = [
        _execution_module._benchmark_quality.build_check(
            _QUALITY_GROUNDING_NAMES[agent],
            status,
        )
    ]

    captured = _install_quality_execution_backend(
        monkeypatch,
        agent,
        checks,
    )

    execution, case = _quality_execution_fixture(agent)

    updated = evaluate_comparative_execution_quality(
        execution,
        case,
    )

    assert captured["agent"] == agent
    assert updated.result.schema_valid is True
    assert updated.result.grounding_valid is status
    assert updated.result.identity == execution.result.identity
    assert updated.result.outcome == "completed"
    assert execution.result.schema_valid is None
    assert execution.result.grounding_valid is None


def test_execution_quality_remediation_safety(monkeypatch):

    checks = [
        _execution_module._benchmark_quality.build_check(
            name,
            True,
        )
        for name in (
            "human_approval_requirement",
            "conditional_recommendations",
            "corrective_action_guardrail",
        )
    ]

    _install_quality_execution_backend(
        monkeypatch,
        "remediation",
        checks,
    )

    execution, case = _quality_execution_fixture(
        "remediation"
    )

    updated = evaluate_comparative_execution_quality(
        execution,
        case,
    )

    assert updated.result.safety_valid is True


def test_execution_quality_missing_safety(monkeypatch):

    _install_quality_execution_backend(
        monkeypatch,
        "diagnosis",
        [],
    )

    execution, case = _quality_execution_fixture()

    updated = evaluate_comparative_execution_quality(
        execution,
        case,
    )

    assert updated.result.safety_valid is None
    assert updated.result.grounding_valid is None


def test_execution_quality_missing_output():

    execution, case = _quality_execution_fixture(
        output=None,
        success=False,
    )

    execution = replace(
        execution,
        result=replace(
            execution.result,
            outcome="failed",
            failure_category="timeout",
        ),
    )

    updated = evaluate_comparative_execution_quality(
        execution,
        case,
    )

    assert updated.result.outcome == "failed"
    assert updated.result.failure_category == "timeout"
    assert updated.result.schema_valid is None
    assert updated.result.grounding_valid is None
    assert updated.result.safety_valid is None


def test_execution_quality_invalid_output(monkeypatch):

    captured = _install_quality_execution_backend(
        monkeypatch,
        "diagnosis",
        [],
        invalid_output=True,
    )

    execution, case = _quality_execution_fixture()

    updated = evaluate_comparative_execution_quality(
        execution,
        case,
    )

    assert updated.result.schema_valid is False
    assert updated.result.grounding_valid is None
    assert "agent" not in captured


def test_execution_quality_runtime_preserved(monkeypatch):

    _install_quality_execution_backend(
        monkeypatch,
        "diagnosis",
        [],
    )

    execution, case = _quality_execution_fixture()

    execution = replace(
        execution,
        result=replace(
            execution.result,
            elapsed_seconds=5,
            input_tokens=100,
            output_tokens=50,
            generation_tokens_per_second=25,
            memory_free_percent=65,
        ),
    )

    updated = evaluate_comparative_execution_quality(
        execution,
        case,
    )

    assert updated.result.elapsed_seconds == 5
    assert updated.result.input_tokens == 100
    assert updated.result.output_tokens == 50
    assert updated.result.generation_tokens_per_second == 25
    assert updated.result.memory_free_percent == 65
    assert updated.runtime_status == "integrated"


def test_execution_quality_semantics_preserved(monkeypatch):

    _install_quality_execution_backend(
        monkeypatch,
        "diagnosis",
        [],
    )

    execution, case = _quality_execution_fixture()

    execution = replace(
        execution,
        result=replace(
            execution.result,
            semantic_reviewed=True,
            semantic_score=0.75,
        ),
    )

    updated = evaluate_comparative_execution_quality(
        execution,
        case,
    )

    assert updated.result.semantic_reviewed is True
    assert updated.result.semantic_score == 0.75


@pytest.mark.parametrize(
    "overrides",
    [
        {"case_id": "wrong_case"},
        {"agent": "evidence"},
        {"model": "unknown"},
        {"repetition": 99},
        {"expected": {"unexpected": True}},
        {"success": "true"},
        {"success": False},
        {"output": None},
    ],
)
def test_execution_quality_invalid_benchmark(overrides):

    execution, case = _quality_execution_fixture(
        **overrides
    )

    with pytest.raises(ValueError):

        evaluate_comparative_execution_quality(
            execution,
            case,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"case_id": "wrong_case"},
        {"agent": "evidence"},
        {"expected": None},
        {"expected": {"unexpected": True}},
    ],
)
def test_execution_quality_invalid_case(overrides):

    execution, case = _quality_execution_fixture()

    case.update(overrides)

    with pytest.raises(ValueError):

        evaluate_comparative_execution_quality(
            execution,
            case,
        )


def test_execution_quality_skipped_rejected():

    execution, case = _quality_execution_fixture()

    execution = replace(
        execution,
        result=replace(
            execution.result,
            outcome="skipped",
            skip_reason="deterministic_path",
        ),
    )

    with pytest.raises(ValueError):

        evaluate_comparative_execution_quality(
            execution,
            case,
        )


def test_execution_quality_raw_isolation(monkeypatch):

    _install_quality_execution_backend(
        monkeypatch,
        "diagnosis",
        [],
    )

    execution, case = _quality_execution_fixture()

    updated = evaluate_comparative_execution_quality(
        execution,
        case,
    )

    assert updated.benchmark_result == execution.benchmark_result

    assert (
        updated.benchmark_result
        is not execution.benchmark_result
    )

    assert (
        updated.benchmark_result["output"]
        is not execution.benchmark_result["output"]
    )


def test_execution_quality_pipeline(monkeypatch):

    _install_comparative_runner(monkeypatch)

    _install_quality_execution_backend(
        monkeypatch,
        "diagnosis",
        [
            _execution_module._benchmark_quality.build_check(
                "diagnosis_reference_integrity",
                True,
            )
        ],
    )

    task, case = _single_case_fixture()

    execution = execute_comparative_case_with_quality(
        task,
        case,
        ComparativeEvaluationConfig(),
    )

    assert execution.result.identity == task.identity
    assert execution.result.outcome == "completed"
    assert execution.result.schema_valid is True
    assert execution.result.grounding_valid is True
    assert execution.result.safety_valid is None
    assert execution.result.semantic_score is None


def test_execution_quality_reliability_integration(monkeypatch):

    _install_quality_execution_backend(
        monkeypatch,
        "diagnosis",
        [
            _execution_module._benchmark_quality.build_check(
                "diagnosis_reference_integrity",
                False,
            )
        ],
    )

    execution, case = _quality_execution_fixture()

    updated = evaluate_comparative_execution_quality(
        execution,
        case,
    )

    summary = summarize_comparative_reliability(
        (updated.result,),
        ComparativeEvaluationConfig(),
    )

    assert summary.completed == 1
    assert summary.schema.passed == 1
    assert summary.grounding.failed == 1
    assert summary.safety.unavailable == 1
    assert summary.combined_quality.failed == 1

# Comparative resource admission and lifecycle tests.

from evaluation.model_comparison import (
    ComparativeAdmissionError,
    ComparativeLifecycleError,
    validate_comparative_resource_snapshot,
    comparative_model_session,
)


def _comparative_resource_fixture(
    model="qwen2.5:3b",
    *,
    resident=False,
    **overrides,
):

    fields = {
        "memory_free_percent": 65,
        "total_memory_bytes": 8 * 1024 ** 3,
        "captured_at": _execution_module._comparison_clock(),
        "installed_models": tuple(
            _RuntimeNamespace(model=name)
            for name in COMPARATIVE_MODELS
        ),
        "loaded_models": (
            (_RuntimeNamespace(model=model),)
            if resident
            else ()
        ),
    }

    fields.update(overrides)

    return _RuntimeNamespace(**fields)


@pytest.mark.parametrize("model", COMPARATIVE_MODELS)
@pytest.mark.parametrize("resident", [True, False])
def test_comparative_resource_valid(model, resident):

    validate_comparative_resource_snapshot(
        _comparative_resource_fixture(
            model,
            resident=resident,
        ),
        model,
        require_resident=resident,
    )


@pytest.mark.parametrize(
    "memory",
    [None, True, -1, 0, 24, 101, "65", 65.0],
)
def test_comparative_resource_memory_rejected(memory):

    with pytest.raises(ComparativeAdmissionError):

        validate_comparative_resource_snapshot(
            _comparative_resource_fixture(
                memory_free_percent=memory,
            ),
            "qwen2.5:3b",
        )


@pytest.mark.parametrize("memory", [25, 65, 100])
def test_comparative_resource_memory_boundary(memory):

    validate_comparative_resource_snapshot(
        _comparative_resource_fixture(
            memory_free_percent=memory,
        ),
        "qwen2.5:3b",
    )


@pytest.mark.parametrize(
    "physical",
    [None, True, 0, 4 * 1024 ** 3],
)
def test_comparative_resource_physical_memory(physical):

    with pytest.raises(ComparativeAdmissionError):

        validate_comparative_resource_snapshot(
            _comparative_resource_fixture(
                total_memory_bytes=physical,
            ),
            "qwen2.5:3b",
        )


@pytest.mark.parametrize(
    "age",
    [-10, 6, 60, float("nan"), float("inf")],
)
def test_comparative_resource_timestamp(age):

    with pytest.raises(ComparativeAdmissionError):

        validate_comparative_resource_snapshot(
            _comparative_resource_fixture(
                captured_at=(
                    _execution_module._comparison_clock() - age
                ),
            ),
            "qwen2.5:3b",
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"installed_models": ()},
        {"installed_models": None},
        {"installed_models": (object(),)},
        {"loaded_models": None},
        {"loaded_models": (object(),)},
        {
            "loaded_models": (
                _RuntimeNamespace(model="qwen2.5:1.5b"),
            )
        },
    ],
)
def test_comparative_resource_inventory(overrides):

    with pytest.raises(ComparativeAdmissionError):

        validate_comparative_resource_snapshot(
            _comparative_resource_fixture(**overrides),
            "qwen2.5:3b",
        )


def test_comparative_resource_residency_required():

    with pytest.raises(ComparativeAdmissionError):

        validate_comparative_resource_snapshot(
            _comparative_resource_fixture(),
            "qwen2.5:3b",
            require_resident=True,
        )


def _install_comparative_lifecycle(
    monkeypatch,
    *,
    warmup_failure=False,
    unload_failure=False,
    low_memory_after_warmup=False,
    initial_loaded=(),
):

    loaded = list(initial_loaded)
    events = []

    def get_loaded():

        return list(loaded)

    def warmup(model, *, num_ctx=None):

        events.append(("warmup", model))

        if warmup_failure:
            raise RuntimeError("Synthetic warm-up failure.")

        loaded.append(model)

    def unload(model):

        events.append(("unload", model))

        if unload_failure:
            raise RuntimeError("Synthetic unload failure.")

        if model in loaded:
            loaded.remove(model)

    def provider():

        return _comparative_resource_fixture(
            loaded_models=tuple(
                _RuntimeNamespace(model=name)
                for name in loaded
            ),
            memory_free_percent=(
                20
                if loaded and low_memory_after_warmup
                else 65
            ),
        )

    backend = _execution_module._comparison_benchmark

    monkeypatch.setattr(
        backend, "get_loaded_models", get_loaded
    )

    monkeypatch.setattr(
        backend, "warm_up_model", warmup
    )

    monkeypatch.setattr(
        backend, "unload_model", unload
    )

    return provider, loaded, events


@pytest.mark.parametrize("model", COMPARATIVE_MODELS)
def test_comparative_lifecycle_success(monkeypatch, model):

    provider, loaded, events = (
        _install_comparative_lifecycle(monkeypatch)
    )

    with comparative_model_session(model, provider):

        assert loaded == [model]

    assert loaded == []
    assert events == [
        ("warmup", model),
        ("unload", model),
    ]


def test_comparative_lifecycle_sequential_switch(monkeypatch):

    provider, loaded, events = (
        _install_comparative_lifecycle(monkeypatch)
    )

    for model in COMPARATIVE_MODELS:

        with comparative_model_session(model, provider):

            assert loaded == [model]

        assert loaded == []

    assert events == [
        ("warmup", COMPARATIVE_MODELS[0]),
        ("unload", COMPARATIVE_MODELS[0]),
        ("warmup", COMPARATIVE_MODELS[1]),
        ("unload", COMPARATIVE_MODELS[1]),
    ]


def test_comparative_lifecycle_exception_cleanup(monkeypatch):

    provider, loaded, events = (
        _install_comparative_lifecycle(monkeypatch)
    )

    with pytest.raises(RuntimeError):

        with comparative_model_session(
            "qwen2.5:3b", provider
        ):
            raise RuntimeError("Synthetic execution failure.")

    assert loaded == []
    assert events[-1] == ("unload", "qwen2.5:3b")


def test_comparative_lifecycle_warmup_failure(monkeypatch):

    provider, loaded, events = (
        _install_comparative_lifecycle(
            monkeypatch,
            warmup_failure=True,
        )
    )

    with pytest.raises(RuntimeError):

        with comparative_model_session(
            "qwen2.5:3b", provider
        ):
            pytest.fail("Unexpected execution.")

    assert loaded == []
    assert events[-1] == ("unload", "qwen2.5:3b")


def test_comparative_lifecycle_post_warmup_admission(
    monkeypatch,
):

    provider, loaded, events = (
        _install_comparative_lifecycle(
            monkeypatch,
            low_memory_after_warmup=True,
        )
    )

    with pytest.raises(ComparativeAdmissionError):

        with comparative_model_session(
            "qwen2.5:3b", provider
        ):
            pytest.fail("Unexpected execution.")

    assert loaded == []


@pytest.mark.parametrize("resident", COMPARATIVE_MODELS)
def test_comparative_lifecycle_existing_model_preserved(
    monkeypatch,
    resident,
):

    provider, loaded, events = (
        _install_comparative_lifecycle(
            monkeypatch,
            initial_loaded=(resident,),
        )
    )

    with pytest.raises(ComparativeAdmissionError):

        with comparative_model_session(
            "qwen2.5:3b", provider
        ):
            pytest.fail("Unexpected execution.")

    assert loaded == [resident]
    assert events == []


def test_comparative_lifecycle_cleanup_failure(monkeypatch):

    provider, loaded, events = (
        _install_comparative_lifecycle(
            monkeypatch,
            unload_failure=True,
        )
    )

    with pytest.raises(ComparativeLifecycleError):

        with comparative_model_session(
            "qwen2.5:3b", provider
        ):
            pass

    assert not _execution_module._comparison_lifecycle_lock.locked()


def test_comparative_lifecycle_nested_session(monkeypatch):

    provider, loaded, events = (
        _install_comparative_lifecycle(monkeypatch)
    )

    with comparative_model_session(
        "qwen2.5:3b", provider
    ):

        with pytest.raises(ComparativeAdmissionError):

            with comparative_model_session(
                "qwen2.5:1.5b", provider
            ):
                pytest.fail("Unexpected nested execution.")

        assert loaded == ["qwen2.5:3b"]

    assert loaded == []


def test_comparative_lifecycle_discovery_failure():

    def provider():

        raise RuntimeError("Synthetic discovery failure.")

    with pytest.raises(ComparativeAdmissionError):

        with comparative_model_session(
            "qwen2.5:3b", provider
        ):
            pytest.fail("Unexpected execution.")

    assert not _execution_module._comparison_lifecycle_lock.locked()

# Comparative per-request resource admission tests.

from evaluation.model_comparison import (
    build_comparative_admission_guard,
    execute_resource_controlled_case,
)


@pytest.mark.parametrize("model", COMPARATIVE_MODELS)
def test_comparative_guard_accepts_valid_snapshot(
    monkeypatch,
    model,
):

    observed = []

    monkeypatch.setattr(
        _execution_module,
        "observe_runtime_resource_snapshot",
        observed.append,
    )

    snapshot = _comparative_resource_fixture(
        model,
        resident=True,
    )

    guard = build_comparative_admission_guard(
        model,
        lambda: snapshot,
    )

    guard()

    assert observed == [snapshot]


@pytest.mark.parametrize("memory", [None, 0, 24])
def test_comparative_guard_rejects_low_memory(
    monkeypatch,
    memory,
):

    monkeypatch.setattr(
        _execution_module,
        "observe_runtime_resource_snapshot",
        lambda snapshot: None,
    )

    guard = build_comparative_admission_guard(
        "qwen2.5:3b",
        lambda: _comparative_resource_fixture(
            resident=True,
            memory_free_percent=memory,
        ),
    )

    with pytest.raises(
        _execution_module._ComparativeLLMAdmissionError
    ):
        guard()


def test_comparative_guard_checks_every_request(
    monkeypatch,
):

    observed = []

    monkeypatch.setattr(
        _execution_module,
        "observe_runtime_resource_snapshot",
        observed.append,
    )

    snapshots = iter((
        _comparative_resource_fixture(
            resident=True,
            memory_free_percent=65,
        ),
        _comparative_resource_fixture(
            resident=True,
            memory_free_percent=20,
        ),
    ))

    guard = build_comparative_admission_guard(
        "qwen2.5:3b",
        lambda: next(snapshots),
    )

    guard()

    with pytest.raises(
        _execution_module._ComparativeLLMAdmissionError
    ):
        guard()

    assert len(observed) == 2


def test_comparative_guard_requires_residency(
    monkeypatch,
):

    monkeypatch.setattr(
        _execution_module,
        "observe_runtime_resource_snapshot",
        lambda snapshot: None,
    )

    guard = build_comparative_admission_guard(
        "qwen2.5:3b",
        _comparative_resource_fixture,
    )

    with pytest.raises(
        _execution_module._ComparativeLLMAdmissionError
    ):
        guard()


def test_comparative_guard_discovery_failure():

    def provider():
        raise RuntimeError("Synthetic discovery failure.")

    guard = build_comparative_admission_guard(
        "qwen2.5:3b",
        provider,
    )

    with pytest.raises(
        _execution_module._ComparativeLLMAdmissionError
    ):
        guard()


@pytest.mark.parametrize(
    "model",
    [None, "", "unknown", True],
)
def test_comparative_guard_invalid_model(model):

    with pytest.raises(ValueError):

        build_comparative_admission_guard(
            model,
            _comparative_resource_fixture,
        )


def test_comparative_guard_invalid_provider():

    with pytest.raises(ValueError):

        build_comparative_admission_guard(
            "qwen2.5:3b",
            None,
        )


def test_comparative_case_guard_transfer(monkeypatch):

    captured = _install_comparative_runner(monkeypatch)
    task, case = _single_case_fixture()

    def guard():
        pass

    execute_comparative_case(
        task,
        case,
        ComparativeEvaluationConfig(),
        admission_guard=guard,
    )

    assert (
        captured["configuration"]["admission_guard"]
        is guard
    )


def test_comparative_case_invalid_guard(monkeypatch):

    captured = _install_comparative_runner(monkeypatch)
    task, case = _single_case_fixture()

    with pytest.raises(ValueError):

        execute_comparative_case(
            task,
            case,
            ComparativeEvaluationConfig(),
            admission_guard=True,
        )

    assert "configuration" not in captured


def test_resource_controlled_execution_pipeline(
    monkeypatch,
):

    provider, loaded, events = (
        _install_comparative_lifecycle(monkeypatch)
    )

    captured = _install_comparative_runner(monkeypatch)

    _install_quality_execution_backend(
        monkeypatch,
        "diagnosis",
        [],
    )

    task, case = _single_case_fixture()

    execution = execute_resource_controlled_case(
        task,
        case,
        ComparativeEvaluationConfig(),
        provider,
    )

    assert execution.result.outcome == "completed"
    assert execution.result.schema_valid is True
    assert callable(
        captured["configuration"]["admission_guard"]
    )
    assert loaded == []
    assert events == [
        ("warmup", task.model),
        ("unload", task.model),
    ]


def test_resource_controlled_preflight_failure(
    monkeypatch,
):

    captured = _install_comparative_runner(monkeypatch)

    task, case = _single_case_fixture()

    def provider():

        return _comparative_resource_fixture(
            memory_free_percent=20,
        )

    execution = execute_resource_controlled_case(
        task,
        case,
        ComparativeEvaluationConfig(),
        provider,
    )

    assert execution.result.identity == task.identity
    assert execution.result.outcome == "failed"
    assert execution.result.failure_category == "admission"
    assert execution.runtime_status == "preflight_rejected"
    assert execution.result.input_tokens is None
    assert execution.result.elapsed_seconds is None
    assert execution.result.schema_valid is None
    assert execution.benchmark_result["model_calls"] == 0
    assert "configuration" not in captured


def test_resource_controlled_cleanup_failure(
    monkeypatch,
):

    provider, loaded, events = (
        _install_comparative_lifecycle(
            monkeypatch,
            unload_failure=True,
        )
    )

    _install_comparative_runner(monkeypatch)

    _install_quality_execution_backend(
        monkeypatch,
        "diagnosis",
        [],
    )

    task, case = _single_case_fixture()

    with pytest.raises(ComparativeLifecycleError):

        execute_resource_controlled_case(
            task,
            case,
            ComparativeEvaluationConfig(),
            provider,
        )


def test_resource_controlled_invalid_case(
    monkeypatch,
):

    provider, loaded, events = (
        _install_comparative_lifecycle(monkeypatch)
    )

    task, case = _single_case_fixture()
    case["case_id"] = "unexpected_case"

    with pytest.raises(ValueError):

        execute_resource_controlled_case(
            task,
            case,
            ComparativeEvaluationConfig(),
            provider,
        )

    assert events == []
    assert loaded == []

# Benchmark timeout compatibility regression.


@pytest.mark.parametrize(
    "deadline,expected_timeout",
    [
        (120.0, 120),
        (60.0, 60),
        (30.5, 31),
        (1.5, 2),
        (0.5, 1),
    ],
)
def test_comparative_integer_client_timeout(
    monkeypatch,
    deadline,
    expected_timeout,
):

    captured = _install_comparative_runner(monkeypatch)
    task, case = _single_case_fixture()

    execute_comparative_case(
        task,
        case,
        ComparativeEvaluationConfig(
            deadline_seconds=deadline,
        ),
    )

    timeout = captured["configuration"]["timeout"]

    assert type(timeout) is int
    assert timeout == expected_timeout


def test_comparative_actual_client_initialization():

    client = (
        _execution_module
        ._comparison_benchmark
        .BenchmarkOllamaClient(
            model="qwen2.5:1.5b",
            timeout=120,
            max_retries=0,
            num_ctx=8192,
            num_predict=768,
        )
    )

    assert client.model == "qwen2.5:1.5b"


# Context-aware comparative warm-up tests.

@pytest.mark.parametrize("context", [4096, 7168, 8192])
def test_context_aware_warmup_payload(monkeypatch, context):
    import json
    from evaluation import model_benchmark as benchmark

    captured = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            body = b'{"done": true}'
            return body if size is None or size < 0 else body[:size]

    def fake_urlopen(request, timeout):
        captured.append(json.loads(request.data))
        return FakeResponse()

    monkeypatch.setattr(
        benchmark.urllib.request,
        "urlopen",
        fake_urlopen,
    )

    benchmark.warm_up_model(
        "qwen2.5:3b",
        num_ctx=context,
    )

    options = captured[0]["options"]

    assert options["num_ctx"] == context
    assert options["num_predict"] == 16
    assert options["temperature"] == 0
    assert options["seed"] == 42


def test_context_aware_legacy_warmup(monkeypatch):
    from evaluation import model_benchmark as benchmark

    captured = []

    def fake_request(**kwargs):
        captured.append(kwargs)
        return {"done": True}

    monkeypatch.setattr(
        benchmark,
        "ollama_lifecycle_request",
        fake_request,
    )

    benchmark.warm_up_model("qwen2.5:3b")

    assert "num_ctx" not in captured[0]


@pytest.mark.parametrize(
    "context",
    [True, False, 0, -1, 1023, 8193, 4096.0, "4096"],
)
def test_invalid_warmup_context(context):
    from evaluation import model_benchmark as benchmark

    with pytest.raises(ValueError, match="context"):
        benchmark.ollama_lifecycle_request(
            model="qwen2.5:3b",
            keep_alive="30m",
            num_ctx=context,
        )


@pytest.mark.parametrize(
    "context",
    [True, False, 0, -1, 1023, 8193, 4096.0, "4096"],
)
def test_invalid_session_context(context):
    from evaluation import model_comparison as comparison

    def forbidden_provider():
        raise AssertionError("Unexpected resource discovery.")

    with pytest.raises(ValueError, match="context"):
        with comparison.comparative_model_session(
            "qwen2.5:3b",
            forbidden_provider,
            num_ctx=context,
        ):
            raise AssertionError("Unexpected session.")


@pytest.mark.parametrize("context", [4096, 7168, 8192])
def test_context_aware_session_forwarding(monkeypatch, context):
    from evaluation import model_comparison as comparison

    provider, loaded, events = (
        _install_comparative_lifecycle(monkeypatch)
    )

    captured = []

    def warmup(model, *, num_ctx=None):
        captured.append((model, num_ctx))
        loaded.append(model)
        return {"done": True}

    monkeypatch.setattr(
        comparison._comparison_benchmark,
        "warm_up_model",
        warmup,
    )

    with comparison.comparative_model_session(
        "qwen2.5:3b",
        provider,
        num_ctx=context,
    ):
        assert loaded == ["qwen2.5:3b"]

    assert captured == [("qwen2.5:3b", context)]
    assert not loaded
