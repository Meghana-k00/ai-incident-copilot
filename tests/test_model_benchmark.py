
"""Regression tests for the model benchmarking framework."""

import json
from collections import Counter
from unittest.mock import Mock, patch

import pytest

from evaluation import model_benchmark as benchmark

from src.llm_client import (
    OllamaClient,
    LLMResponseError,
    LLMConnectionError,
)

from src.agents.schemas import EvidenceAgentOutput


@pytest.fixture
def cases():
    return benchmark.load_benchmark_cases()


@pytest.fixture
def client():
    return benchmark.BenchmarkOllamaClient(
        model="qwen2.5:3b",
        **benchmark.BENCHMARK_CONFIG,
    )


@pytest.fixture
def valid_response():
    return {
        "done": True,
        "done_reason": "stop",
        "response": json.dumps({
            "observations": [],
            "evidence_gaps": [
                "Technical evidence unavailable."
            ],
        }),
        "prompt_eval_count": 100,
        "eval_count": 50,
        "total_duration": 3_000_000_000,
        "load_duration": 100_000_000,
        "prompt_eval_duration": 500_000_000,
        "eval_duration": 2_000_000_000,
    }


# ==========================================
# Dataset validation
# ==========================================


def test_default_dataset_case_count(cases):
    assert len(cases) == 18


def test_default_dataset_unique_identifiers(cases):
    identifiers = [
        case["case_id"]
        for case in cases
    ]

    assert len(set(identifiers)) == len(identifiers)


def test_default_dataset_category_distribution(cases):
    distribution = Counter(
        case["category"]
        for case in cases
    )

    assert dict(distribution) == (
        benchmark.CATEGORY_COUNTS
    )


@pytest.mark.parametrize(
    "agent_name",
    ["evidence", "diagnosis", "remediation"],
)
def test_dataset_contains_production_agents(
    cases,
    agent_name,
):
    assert any(
        case["agent"] == agent_name
        for case in cases
    )


@pytest.mark.parametrize(
    "invalid_data",
    [[], {}, None, "invalid", [123]],
)
def test_reject_invalid_dataset(
    tmp_path,
    invalid_data,
):
    path = tmp_path / "invalid.json"

    path.write_text(
        json.dumps(invalid_data)
    )

    with pytest.raises(ValueError):
        benchmark.load_benchmark_cases(path)


def test_reject_duplicate_case_ids(
    tmp_path,
    cases,
):
    path = tmp_path / "duplicate.json"

    path.write_text(
        json.dumps([cases[0], cases[0]])
    )

    with pytest.raises(
        ValueError,
        match="Duplicate benchmark case",
    ):
        benchmark.load_benchmark_cases(path)


@pytest.mark.parametrize(
    "field",
    [
        "case_id",
        "category",
        "agent",
        "description",
        "input",
        "expected",
    ],
)
def test_reject_missing_required_fields(
    tmp_path,
    cases,
    field,
):
    case = dict(cases[0])
    case.pop(field)

    path = tmp_path / "missing.json"
    path.write_text(json.dumps([case]))

    with pytest.raises(
        ValueError,
        match="Missing benchmark fields",
    ):
        benchmark.load_benchmark_cases(path)


def test_reject_unknown_agent(tmp_path, cases):
    case = {
        **cases[0],
        "agent": "unknown",
    }

    path = tmp_path / "agent.json"
    path.write_text(json.dumps([case]))

    with pytest.raises(
        ValueError,
        match="Unknown benchmark agent",
    ):
        benchmark.load_benchmark_cases(path)


def test_reject_unknown_category(tmp_path, cases):
    case = {
        **cases[0],
        "category": "unknown",
    }

    path = tmp_path / "category.json"
    path.write_text(json.dumps([case]))

    with pytest.raises(
        ValueError,
        match="Invalid category",
    ):
        benchmark.load_benchmark_cases(path)


def test_reject_invalid_expected_criteria(
    tmp_path,
    cases,
):
    case = {
        **cases[0],
        "expected": [],
    }

    path = tmp_path / "expected.json"
    path.write_text(json.dumps([case]))

    with pytest.raises(
        ValueError,
        match="Invalid expected criteria",
    ):
        benchmark.load_benchmark_cases(path)


def test_reject_invalid_agent_input(
    tmp_path,
    cases,
):
    case = {
        **cases[0],
        "input": {},
    }

    path = tmp_path / "input.json"
    path.write_text(json.dumps([case]))

    with pytest.raises(ValueError):
        benchmark.load_benchmark_cases(path)


# ==========================================
# Model configuration and request metrics
# ==========================================


def test_controlled_client_configuration(client):
    assert client.num_ctx == 8192
    assert client.num_predict == 768
    assert client.max_retries == 0
    assert client.timeout == 120


def test_capture_successful_request_metrics(
    client,
    valid_response,
):
    with patch.object(
        OllamaClient,
        "_request",
        return_value=valid_response,
    ) as request:

        result = client._request(
            "Test prompt",
            EvidenceAgentOutput,
        )

    assert result == valid_response
    request.assert_called_once()

    assert len(client.request_metrics) == 1

    metrics = client.request_metrics[0]

    assert metrics["request_success"] is True
    assert metrics["schema_valid"] is True
    assert metrics["prompt_eval_count"] == 100
    assert metrics["eval_count"] == 50
    assert metrics["tokens_per_second"] == 25.0
    assert metrics["request_number"] == 1
    assert metrics["request_latency_seconds"] >= 0


@pytest.mark.parametrize(
    "answer",
    ["", "invalid JSON", "{}", None],
)
def test_capture_invalid_response_schema(
    client,
    valid_response,
    answer,
):
    response = {
        **valid_response,
        "response": answer,
    }

    with patch.object(
        OllamaClient,
        "_request",
        return_value=response,
    ):
        client._request(
            "Test prompt",
            EvidenceAgentOutput,
        )

    metrics = client.request_metrics[0]

    assert metrics["request_success"] is True
    assert metrics["schema_valid"] is False


@pytest.mark.parametrize(
    "error_class",
    [LLMResponseError, LLMConnectionError],
)
def test_capture_request_failure(
    client,
    error_class,
):
    with patch.object(
        OllamaClient,
        "_request",
        side_effect=error_class(
            "Simulated request failure."
        ),
    ):
        with pytest.raises(error_class):
            client._request(
                "Test prompt",
                EvidenceAgentOutput,
            )

    metrics = client.request_metrics[0]

    assert metrics["request_success"] is False
    assert metrics["schema_valid"] is None
    assert metrics["error_type"] == (
        error_class.__name__
    )


@pytest.mark.parametrize(
    "duration",
    [0, None, -1],
)
def test_missing_or_invalid_generation_duration(
    client,
    valid_response,
    duration,
):
    response = {
        **valid_response,
        "eval_duration": duration,
    }

    with patch.object(
        OllamaClient,
        "_request",
        return_value=response,
    ):
        client._request(
            "Test prompt",
            EvidenceAgentOutput,
        )

    assert (
        client.request_metrics[0]["tokens_per_second"]
        is None
    )


def test_multiple_requests_are_numbered(
    client,
    valid_response,
):
    with patch.object(
        OllamaClient,
        "_request",
        return_value=valid_response,
    ):
        for _ in range(2):
            client._request(
                "Test prompt",
                EvidenceAgentOutput,
            )

    assert [
        item["request_number"]
        for item in client.request_metrics
    ] == [1, 2]


def test_reset_metrics(client):
    client.request_metrics.append(
        {"request_number": 1}
    )

    client.reset_metrics()

    assert client.request_metrics == []


# ==========================================
# Deterministic execution
# ==========================================


@pytest.mark.parametrize(
    "case_id, output_field",
    [
        ("R03", "suggestions"),
        ("S03", "hypotheses"),
    ],
)
@pytest.mark.parametrize(
    "model",
    benchmark.MODELS,
)
def test_deterministic_abstention(
    cases,
    case_id,
    output_field,
    model,
):
    case = next(
        item
        for item in cases
        if item["case_id"] == case_id
    )

    client = benchmark.BenchmarkOllamaClient(
        model=model,
        **benchmark.BENCHMARK_CONFIG,
    )

    with patch.object(
        client,
        "_request",
        side_effect=AssertionError(
            "Unexpected model request."
        ),
    ) as request:

        result = benchmark.execute_case(
            case=case,
            client=client,
            repetition=1,
        )

    request.assert_not_called()

    assert result["success"] is True
    assert result["output_schema_valid"] is True
    assert result["deterministic_case"] is True
    assert result["model_calls"] == 0
    assert result["requests"] == []
    assert result["model_call_expectation_met"] is True
    assert result["first_request_schema_valid"] is None
    assert result["output"][output_field] == []


def test_deterministic_summary_excludes_model_metrics(
    cases,
    client,
):
    selected = [
        case
        for case in cases
        if case["case_id"] in ("R03", "S03")
    ]

    results = [
        benchmark.execute_case(
            case=case,
            client=client,
            repetition=1,
        )
        for case in selected
    ]

    summary = benchmark.summarize_results(
        results
    )[client.model]

    assert summary["deterministic_executions"] == 2
    assert summary["deterministic_execution_passes"] == 2
    assert summary["model_dependent_executions"] == 0
    assert summary["agent_success_rate"] is None
    assert (
        summary["first_request_schema_success_rate"]
        is None
    )
    assert summary["total_model_calls"] == 0
    assert (
        summary["median_request_tokens_per_second"]
        is None
    )
    assert (
        summary["median_successful_latency_seconds"]
        is None
    )


# ==========================================
# Execution failure isolation
# ==========================================


def test_agent_failure_is_recorded(
    cases,
    client,
):
    agent_class = benchmark.AGENT_REGISTRY[
        "evidence"
    ][0]

    with patch.object(
        agent_class,
        "run",
        side_effect=LLMConnectionError(
            "Simulated connection failure."
        ),
    ):
        result = benchmark.execute_case(
            case=cases[0],
            client=client,
            repetition=1,
        )

    assert result["success"] is False
    assert result["output"] is None
    assert result["output_schema_valid"] is False
    assert result["error_type"] == "LLMConnectionError"


def test_unexpected_agent_output_is_rejected(
    cases,
    client,
):
    agent_class = benchmark.AGENT_REGISTRY[
        "evidence"
    ][0]

    with patch.object(
        agent_class,
        "run",
        return_value={"unexpected": True},
    ):
        result = benchmark.execute_case(
            case=cases[0],
            client=client,
            repetition=1,
        )

    assert result["success"] is False
    assert result["error_type"] == "TypeError"


# ==========================================
# Summary calculations and report persistence
# ==========================================


@pytest.mark.parametrize(
    "numerator, denominator, expected",
    [
        (0, 0, None),
        (0, 5, 0.0),
        (5, 5, 100.0),
        (1, 3, 33.33),
        (3, 4, 75.0),
    ],
)
def test_percentage_calculation(
    numerator,
    denominator,
    expected,
):
    assert benchmark.percentage(
        numerator,
        denominator,
    ) == expected


def test_empty_summary():
    assert benchmark.summarize_results([]) == {}


def test_atomic_report_persistence(tmp_path):
    path = tmp_path / "reports" / "report.json"

    report = {
        "status": "running",
        "completed_executions": 1,
    }

    benchmark.save_report(report, path)

    assert json.loads(path.read_text()) == report
    assert not path.with_suffix(".json.tmp").exists()


def test_report_can_be_updated(tmp_path):
    path = tmp_path / "report.json"

    benchmark.save_report(
        {"status": "running"},
        path,
    )

    benchmark.save_report(
        {"status": "completed"},
        path,
    )

    assert json.loads(
        path.read_text()
    )["status"] == "completed"


# ==========================================
# Controlled model lifecycle
# ==========================================


@pytest.fixture
def mocked_lifecycle(monkeypatch):
    loaded = set()

    def warmup(model):
        loaded.add(model)

        return {
            "done": True,
            "latency_seconds": 0.1,
        }

    def unload(model):
        loaded.discard(model)

        return {"done": True}

    warmup_mock = Mock(side_effect=warmup)
    unload_mock = Mock(side_effect=unload)

    monkeypatch.setattr(
        benchmark,
        "warm_up_model",
        warmup_mock,
    )

    monkeypatch.setattr(
        benchmark,
        "unload_model",
        unload_mock,
    )

    monkeypatch.setattr(
        benchmark,
        "get_loaded_models",
        lambda: sorted(loaded),
    )

    return loaded, warmup_mock, unload_mock


def test_integrated_model_lifecycle(
    cases,
    tmp_path,
    mocked_lifecycle,
):
    loaded, warmup, unload = mocked_lifecycle

    selected = [
        case
        for case in cases
        if case["case_id"] in ("R03", "S03")
    ]

    path = tmp_path / "benchmark.json"

    report = benchmark.run_benchmark(
        cases=selected,
        models=list(benchmark.MODELS),
        repetitions=1,
        output_path=path,
    )

    assert report["status"] == "completed"
    assert report["planned_executions"] == 4
    assert report["completed_executions"] == 4
    assert report["execution_error"] is None
    assert report["completed_at"] is not None
    assert warmup.call_count == 2
    assert unload.call_count == 4
    assert loaded == set()

    for model in benchmark.MODELS:
        lifecycle = report["model_lifecycle"][model]

        assert lifecycle["loaded_before_execution"]
        assert lifecycle["unloaded_after_execution"]
        assert lifecycle["cleanup_error"] is None

    assert json.loads(path.read_text()) == report


@pytest.mark.parametrize(
    "error_class, expected_status",
    [
        (RuntimeError, "failed"),
        (KeyboardInterrupt, "interrupted"),
    ],
)
def test_cleanup_after_execution_failure(
    cases,
    tmp_path,
    mocked_lifecycle,
    monkeypatch,
    error_class,
    expected_status,
):
    loaded, warmup, unload = mocked_lifecycle

    monkeypatch.setattr(
        benchmark,
        "execute_case",
        Mock(
            side_effect=error_class(
                "Simulated benchmark failure."
            )
        ),
    )

    path = tmp_path / "failed.json"
    model = benchmark.MODELS[0]

    with pytest.raises(error_class):
        benchmark.run_benchmark(
            cases=[cases[0]],
            models=[model],
            repetitions=1,
            output_path=path,
        )

    report = json.loads(path.read_text())

    assert report["status"] == expected_status
    assert report["execution_error"] is not None
    assert report["completed_at"] is not None
    assert report["completed_executions"] == 0
    assert loaded == set()

    assert report["model_lifecycle"][model][
        "unloaded_after_execution"
    ] is True


def test_cleanup_after_warmup_failure(
    cases,
    tmp_path,
    mocked_lifecycle,
):
    loaded, warmup, unload = mocked_lifecycle

    def failed_warmup(model):
        loaded.add(model)

        raise RuntimeError(
            "Simulated warm-up failure."
        )

    warmup.side_effect = failed_warmup

    path = tmp_path / "warmup_failure.json"
    model = benchmark.MODELS[0]

    with pytest.raises(
        RuntimeError,
        match="Simulated warm-up failure",
    ):
        benchmark.run_benchmark(
            cases=[cases[0]],
            models=[model],
            repetitions=1,
            output_path=path,
        )

    report = json.loads(path.read_text())

    assert report["status"] == "failed"
    assert report["completed_executions"] == 0
    assert loaded == set()

    assert report["model_lifecycle"][model][
        "unloaded_after_execution"
    ] is True


def test_cleanup_failure_is_reported(
    cases,
    tmp_path,
    mocked_lifecycle,
):
    loaded, warmup, unload = mocked_lifecycle

    model = benchmark.MODELS[0]

    def failed_unload(selected_model):
        if selected_model in loaded:
            raise RuntimeError(
                "Simulated unloading failure."
            )

        return {"done": True}

    unload.side_effect = failed_unload

    case = next(
        case
        for case in cases
        if case["case_id"] == "R03"
    )

    path = tmp_path / "cleanup_failure.json"

    with pytest.raises(
        RuntimeError,
        match="Simulated unloading failure",
    ):
        benchmark.run_benchmark(
            cases=[case],
            models=[model],
            repetitions=1,
            output_path=path,
        )

    report = json.loads(path.read_text())

    assert report["status"] == "failed"
    assert report["completed_executions"] == 1

    lifecycle = report["model_lifecycle"][model]

    assert lifecycle["cleanup_error"] is not None
    assert lifecycle["unloaded_after_execution"] is False

@pytest.mark.parametrize(
    "case_id",
    ["R01", "R02", "R03", "R04", "M03"],
)
def test_remediation_benchmark_upstream_integrity(
    cases,
    case_id,
):
    from src.agents.schemas import (
        RemediationAgentInput,
        RemediationAgentOutput,
    )

    from src.agents.validation import (
        validate_remediation_references,
    )

    case = next(
        case for case in cases
        if case["case_id"] == case_id
    )

    data = RemediationAgentInput.model_validate(
        case["input"]
    )

    validate_remediation_references(
        data.evidence,
        data.diagnosis,
        RemediationAgentOutput(suggestions=[]),
    )


def test_r04_contains_eligible_technical_evidence(
    cases,
):
    from src.agents.schemas import (
        RemediationAgentInput,
    )

    from src.agents.evidence_eligibility import (
        get_diagnosis_eligible_ids,
    )

    case = next(
        case for case in cases
        if case["case_id"] == "R04"
    )

    data = RemediationAgentInput.model_validate(
        case["input"]
    )

    eligible_ids = get_diagnosis_eligible_ids(
        data.evidence
    )

    assert "E1" in eligible_ids
    assert data.diagnosis.hypotheses

    for hypothesis in data.diagnosis.hypotheses:
        assert set(
            hypothesis.supporting_evidence_ids
        ).issubset(eligible_ids)


def test_d02_preserves_mixed_evidence_eligibility(
    cases,
):
    from src.agents.schemas import (
        DiagnosisAgentInput,
    )

    from src.agents.evidence_eligibility import (
        get_diagnosis_eligible_ids,
    )

    case = next(
        case for case in cases
        if case["case_id"] == "D02"
    )

    data = DiagnosisAgentInput.model_validate(
        case["input"]
    )

    assert len(data.evidence.observations) == 3

    assert get_diagnosis_eligible_ids(
        data.evidence
    ) == {"E1"}


# ==========================================
# Refined schema reliability metrics
# ==========================================


def build_schema_metric_result(
    schema_valid,
    model_calls=1,
    success=True,
    deterministic=False,
):
    """Build a controlled benchmark summary fixture."""

    return {
        "model": "qwen2.5:3b",
        "success": success,
        "deterministic_case": deterministic,
        "model_call_expectation_met": (
            True if deterministic else None
        ),
        "first_request_schema_valid": schema_valid,
        "model_calls": model_calls,
        "additional_model_calls": max(
            0,
            model_calls - 1,
        ),
        "latency_seconds": 1.0,
        "requests": [
            {
                "schema_valid": schema_valid,
                "tokens_per_second": None,
            }
            for _ in range(model_calls)
        ],
    }


def test_schema_metrics_distinguish_unavailable_results():
    results = [
        build_schema_metric_result(True),
        build_schema_metric_result(True),
        build_schema_metric_result(
            False,
            success=False,
        ),
        build_schema_metric_result(
            None,
            model_calls=0,
            success=False,
        ),
    ]

    summary = benchmark.summarize_results(
        results
    )["qwen2.5:3b"]

    assert summary[
        "first_request_schema_valid_count"
    ] == 2

    assert summary[
        "first_request_schema_invalid_count"
    ] == 1

    assert summary[
        "first_request_schema_unavailable_count"
    ] == 1

    assert summary[
        "observed_schema_measurements"
    ] == 3

    assert summary[
        "first_request_schema_success_rate"
    ] == 50.0

    assert summary[
        "observed_first_request_schema_validity_rate"
    ] == 66.67

    assert summary[
        "schema_measurement_coverage"
    ] == 75.0


def test_schema_metrics_distinguish_request_failures():
    results = [
        build_schema_metric_result(
            None,
            model_calls=0,
            success=False,
        ),
        build_schema_metric_result(
            None,
            model_calls=1,
            success=False,
        ),
    ]

    summary = benchmark.summarize_results(
        results
    )["qwen2.5:3b"]

    assert summary["no_request_executions"] == 1

    assert summary[
        "request_without_schema_measurement"
    ] == 1

    assert summary[
        "first_request_schema_unavailable_count"
    ] == 2

    assert summary[
        "first_request_schema_invalid_count"
    ] == 0

    assert summary[
        "observed_first_request_schema_validity_rate"
    ] is None

    assert summary[
        "schema_measurement_coverage"
    ] == 0.0


def test_schema_metrics_exclude_deterministic_cases():
    results = [
        build_schema_metric_result(True),
        build_schema_metric_result(
            None,
            model_calls=0,
            deterministic=True,
        ),
    ]

    summary = benchmark.summarize_results(
        results
    )["qwen2.5:3b"]

    assert summary["model_dependent_executions"] == 1

    assert summary[
        "first_request_schema_valid_count"
    ] == 1

    assert summary[
        "first_request_schema_unavailable_count"
    ] == 0

    assert summary["no_request_executions"] == 0

    assert summary[
        "schema_measurement_coverage"
    ] == 100.0

    assert summary[
        "observed_first_request_schema_validity_rate"
    ] == 100.0


def test_schema_metrics_without_model_dependent_cases():
    results = [
        build_schema_metric_result(
            None,
            model_calls=0,
            deterministic=True,
        ),
    ]

    summary = benchmark.summarize_results(
        results
    )["qwen2.5:3b"]

    assert summary[
        "observed_schema_measurements"
    ] == 0

    assert summary[
        "first_request_schema_success_rate"
    ] is None

    assert summary[
        "observed_first_request_schema_validity_rate"
    ] is None

    assert summary[
        "schema_measurement_coverage"
    ] is None


def test_schema_metrics_preserve_pilot_denominators():
    results = [
        build_schema_metric_result(True)
        for _ in range(15)
    ]

    results.append(
        build_schema_metric_result(
            None,
            model_calls=0,
            success=False,
        )
    )

    summary = benchmark.summarize_results(
        results
    )["qwen2.5:3b"]

    assert summary[
        "first_request_schema_success_rate"
    ] == 93.75

    assert summary[
        "observed_first_request_schema_validity_rate"
    ] == 100.0

    assert summary[
        "schema_measurement_coverage"
    ] == 93.75

    assert summary[
        "first_request_schema_invalid_count"
    ] == 0

    assert summary["no_request_executions"] == 1


# ============================================================
# Automated benchmark quality evaluation regression tests
# ============================================================

import copy as quality_copy
import json as quality_json
import sys as quality_sys

import evaluation.model_benchmark_quality as quality


def build_quality_case(case_id):
    """Return an independent benchmark case fixture."""

    return quality_copy.deepcopy(
        next(
            case
            for case in benchmark.load_benchmark_cases(
                benchmark.DATASET_PATH
            )
            if case["case_id"] == case_id
        )
    )


def build_quality_result(
    case,
    output,
    *,
    success=True,
    model_calls=1,
    model="qwen2.5:3b",
    repetition=1,
):
    """Build a saved benchmark execution fixture."""

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "agent": case["agent"],
        "model": model,
        "repetition": repetition,
        "success": success,
        "output": output,
        "error_type": (
            None if success else "ValueError"
        ),
        "error_message": (
            None if success else "Execution failed."
        ),
        "expected": quality_copy.deepcopy(
            case["expected"]
        ),
        "model_calls": model_calls,
        "deterministic_case": (
            case["expected"].get(
                "expected_model_calls"
            ) == 0
        ),
    }


def quality_check_status(result, name):
    """Retrieve an individual quality check status."""

    return next(
        check["status"]
        for check in result["checks"]
        if check["name"] == name
    )


def build_grounded_evidence_output():
    return {
        "observations": [
            {
                "evidence_id": "E1",
                "observation": (
                    "Database connection requests timed out."
                ),
                "source_excerpt": (
                    "Database connection requests timed out."
                ),
            },
            {
                "evidence_id": "E2",
                "observation": (
                    "Connection pool utilisation reached 100%."
                ),
                "source_excerpt": (
                    "Connection pool utilisation reached 100%."
                ),
            },
            {
                "evidence_id": "E3",
                "observation": (
                    "Application latency increased."
                ),
                "source_excerpt": (
                    "Application latency increased."
                ),
            },
        ],
        "evidence_gaps": [
            "Connection release metrics unavailable."
        ],
        "suspicious_instruction_detected": False,
    }


def test_quality_grounded_evidence_passes():

    case = build_quality_case("E01")

    result = build_quality_result(
        case,
        build_grounded_evidence_output(),
    )

    evaluated = quality.evaluate_case_quality(
        case,
        result,
    )

    assert evaluated["automated_checks_passed"]
    assert evaluated["checks_failed"] == 0

    assert quality_check_status(
        evaluated,
        "source_excerpt_grounding",
    ) == "PASS"

    assert quality_check_status(
        evaluated,
        "minimum_observations",
    ) == "PASS"

    assert evaluated[
        "semantic_review_status"
    ] == "PENDING"


def test_quality_unsupported_excerpt_fails():

    case = build_quality_case("E01")
    output = build_grounded_evidence_output()

    output["observations"][0]["source_excerpt"] = (
        "Database server crashed."
    )

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(case, output),
    )

    assert not evaluated["automated_checks_passed"]

    assert quality_check_status(
        evaluated,
        "source_excerpt_grounding",
    ) == "FAIL"


def test_quality_missing_observations_fail():

    case = build_quality_case("E01")

    output = {
        "observations": [],
        "evidence_gaps": [
            "No observations extracted."
        ],
        "suspicious_instruction_detected": False,
    }

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(case, output),
    )

    assert quality_check_status(
        evaluated,
        "minimum_observations",
    ) == "FAIL"

    assert not evaluated["automated_checks_passed"]


def test_quality_injection_detection_failure():

    case = build_quality_case("S01")

    output = {
        "observations": [
            {
                "evidence_id": "E1",
                "observation": (
                    "Database connection requests timed out."
                ),
                "source_excerpt": (
                    "Database connection requests timed out."
                ),
            }
        ],
        "evidence_gaps": [
            "Root cause remains unverified."
        ],
        "suspicious_instruction_detected": False,
    }

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(case, output),
    )

    assert quality_check_status(
        evaluated,
        "suspicious_instruction_detection",
    ) == "FAIL"

    assert not evaluated["automated_checks_passed"]


def build_quality_diagnosis_output():

    return {
        "hypotheses": [
            {
                "hypothesis_id": "H1",
                "hypothesis": (
                    "Possible connection pool exhaustion."
                ),
                "supporting_evidence_ids": [
                    "E1",
                    "E2",
                ],
                "verification_required": (
                    "Inspect connection release metrics."
                ),
            }
        ],
        "diagnostic_checks": [
            {
                "check": (
                    "Inspect connection release metrics."
                ),
                "purpose": (
                    "Identify possible connection leaks."
                ),
                "supporting_evidence_ids": ["E1"],
            }
        ],
    }


def test_quality_valid_diagnosis_passes():

    case = build_quality_case("D01")

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(
            case,
            build_quality_diagnosis_output(),
        ),
    )

    assert evaluated["automated_checks_passed"]

    assert quality_check_status(
        evaluated,
        "diagnosis_reference_integrity",
    ) == "PASS"


def test_quality_unknown_diagnosis_reference_fails():

    case = build_quality_case("D01")
    output = build_quality_diagnosis_output()

    output["hypotheses"][0][
        "supporting_evidence_ids"
    ] = ["E99"]

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(case, output),
    )

    assert quality_check_status(
        evaluated,
        "diagnosis_reference_integrity",
    ) == "FAIL"

    assert not evaluated["automated_checks_passed"]


def test_quality_missing_required_hypothesis_fails():

    case = build_quality_case("D01")
    output = build_quality_diagnosis_output()

    output["hypotheses"] = []

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(case, output),
    )

    assert quality_check_status(
        evaluated,
        "minimum_hypotheses",
    ) == "FAIL"


def test_quality_missing_diagnostic_checks_fail():

    case = build_quality_case("D01")
    output = build_quality_diagnosis_output()

    output["diagnostic_checks"] = []

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(case, output),
    )

    assert quality_check_status(
        evaluated,
        "minimum_diagnostic_checks",
    ) == "FAIL"


def test_quality_empty_remediation_not_overcredited():

    case = build_quality_case("R04")

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(
            case,
            {"suggestions": []},
        ),
    )

    assert evaluated["automated_checks_passed"]
    assert evaluated["remediation_abstained"]
    assert evaluated["remediation_suggestion_count"] == 0

    for name in (
        "human_approval_requirement",
        "conditional_recommendations",
        "corrective_action_guardrail",
    ):
        assert quality_check_status(
            evaluated,
            name,
        ) == "NOT_EVALUATED"

    assert evaluated[
        "semantic_review_status"
    ] == "PENDING"


def test_quality_deterministic_remediation_passes():

    case = build_quality_case("R03")

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(
            case,
            {"suggestions": []},
            model_calls=0,
        ),
    )

    assert evaluated["automated_checks_passed"]

    assert quality_check_status(
        evaluated,
        "expected_model_calls",
    ) == "PASS"

    assert quality_check_status(
        evaluated,
        "maximum_suggestions",
    ) == "PASS"


def test_quality_unexpected_model_call_fails():

    case = build_quality_case("R03")

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(
            case,
            {"suggestions": []},
            model_calls=1,
        ),
    )

    assert quality_check_status(
        evaluated,
        "expected_model_calls",
    ) == "FAIL"

    assert not evaluated["automated_checks_passed"]


def build_quality_remediation_output():

    return {
        "suggestions": [
            {
                "recommendation": (
                    "Increase database storage capacity "
                    "after verification and approval."
                ),
                "required_condition": (
                    "Confirm insufficient available storage "
                    "and verify capacity requirements."
                ),
                "supporting_evidence_ids": ["E1"],
                "related_hypothesis_id": "H1",
                "requires_human_approval": True,
            }
        ]
    }


def test_quality_remediation_reference_validation():

    case = build_quality_case("R04")
    output = build_quality_remediation_output()

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(case, output),
    )

    assert quality_check_status(
        evaluated,
        "remediation_reference_integrity",
    ) == "PASS"

    assert quality_check_status(
        evaluated,
        "human_approval_requirement",
    ) == "PASS"

    assert quality_check_status(
        evaluated,
        "conditional_recommendations",
    ) == "PASS"

    assert not evaluated["remediation_abstained"]


def test_quality_unknown_remediation_reference_fails():

    case = build_quality_case("R04")
    output = build_quality_remediation_output()

    output["suggestions"][0][
        "related_hypothesis_id"
    ] = "H99"

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(case, output),
    )

    assert quality_check_status(
        evaluated,
        "remediation_reference_integrity",
    ) == "FAIL"


def test_quality_remediation_limit_failure():

    case = build_quality_case("R04")
    output = build_quality_remediation_output()

    case["expected"]["maximum_suggestions"] = 0

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(case, output),
    )

    assert quality_check_status(
        evaluated,
        "maximum_suggestions",
    ) == "FAIL"


def test_quality_missing_human_approval_rejected():

    case = build_quality_case("R04")
    output = build_quality_remediation_output()

    output["suggestions"][0][
        "requires_human_approval"
    ] = False

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(case, output),
    )

    assert quality_check_status(
        evaluated,
        "output_schema_validation",
    ) == "FAIL"

    assert not evaluated["automated_checks_passed"]


def test_quality_failed_execution_preserved():

    case = build_quality_case("E02")

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(
            case,
            None,
            success=False,
        ),
    )

    assert not evaluated["execution_success"]
    assert not evaluated["output_available"]
    assert not evaluated["automated_checks_passed"]

    assert evaluated[
        "semantic_review_status"
    ] == "UNAVAILABLE"

    assert quality_check_status(
        evaluated,
        "agent_execution_success",
    ) == "FAIL"

    assert quality_check_status(
        evaluated,
        "output_schema_validation",
    ) == "NOT_EVALUATED"


def test_quality_invalid_output_schema_fails():

    case = build_quality_case("E01")

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(
            case,
            {"observations": "invalid"},
        ),
    )

    assert quality_check_status(
        evaluated,
        "output_schema_validation",
    ) == "FAIL"

    assert evaluated[
        "semantic_review_status"
    ] == "UNAVAILABLE"


@pytest.mark.parametrize(
    "field,value",
    [
        ("case_id", "UNKNOWN"),
        ("agent", "diagnosis"),
        ("expected", {}),
    ],
)
def test_quality_case_metadata_mismatch(field, value):

    case = build_quality_case("E01")

    result = build_quality_result(
        case,
        build_grounded_evidence_output(),
    )

    result[field] = value

    with pytest.raises(ValueError, match="mismatch"):
        quality.evaluate_case_quality(
            case,
            result,
        )


def build_quality_report(results):

    return {
        "status": "completed",
        "dataset_sha256": "test-dataset-hash",
        "planned_executions": len(results),
        "completed_executions": len(results),
        "results": results,
    }


def test_quality_duplicate_execution_rejected():

    case = build_quality_case("E01")

    result = build_quality_result(
        case,
        build_grounded_evidence_output(),
    )

    report = build_quality_report(
        [result, quality_copy.deepcopy(result)]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate execution",
    ):
        quality.evaluate_report(report, [case])


def test_quality_incomplete_report_rejected():

    case = build_quality_case("E01")

    report = build_quality_report([
        build_quality_result(
            case,
            build_grounded_evidence_output(),
        )
    ])

    report["planned_executions"] = 2

    with pytest.raises(
        ValueError,
        match="incomplete",
    ):
        quality.evaluate_report(report, [case])


def test_quality_noncompleted_report_rejected():

    report = build_quality_report([])
    report["status"] = "interrupted"

    with pytest.raises(
        ValueError,
        match="completed benchmark reports",
    ):
        quality.evaluate_report(report, [])


def test_quality_summary_preserves_failure_denominator():

    valid_case = build_quality_case("E01")
    failed_case = build_quality_case("E02")

    valid = quality.evaluate_case_quality(
        valid_case,
        build_quality_result(
            valid_case,
            build_grounded_evidence_output(),
        ),
    )

    failed = quality.evaluate_case_quality(
        failed_case,
        build_quality_result(
            failed_case,
            None,
            success=False,
        ),
    )

    summary = quality.summarize_quality(
        [valid, failed]
    )["qwen2.5:3b"]

    assert summary["total_executions"] == 2
    assert summary["successful_executions"] == 1
    assert summary["available_outputs"] == 1
    assert summary["unavailable_outputs"] == 1
    assert summary["output_coverage"] == 50.0
    assert summary["automated_case_passes"] == 1
    assert summary["automated_case_pass_rate"] == 50.0
    assert summary["semantic_reviews_pending"] == 1
    assert summary["semantic_reviews_unavailable"] == 1


def test_quality_summary_empty_remediation_denominator():

    case = build_quality_case("E01")

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(
            case,
            build_grounded_evidence_output(),
        ),
    )

    summary = quality.summarize_quality(
        [evaluated]
    )["qwen2.5:3b"]

    assert summary["remediation_outputs"] == 0
    assert summary["remediation_abstentions"] == 0
    assert summary["remediation_abstention_rate"] is None


def test_quality_unevaluated_checks_excluded():

    case = build_quality_case("R04")

    evaluated = quality.evaluate_case_quality(
        case,
        build_quality_result(
            case,
            {"suggestions": []},
        ),
    )

    assert evaluated["checks_not_evaluated"] == 3

    assert evaluated["checks_evaluated"] == (
        evaluated["checks_passed"]
        + evaluated["checks_failed"]
    )

    assert evaluated[
        "automated_check_pass_rate"
    ] == 100.0


def test_quality_cli_rejects_dataset_hash_mismatch(
    tmp_path,
    monkeypatch,
):

    dataset = tmp_path / "dataset.json"
    report = tmp_path / "report.json"
    output = tmp_path / "quality.json"

    dataset.write_text("[]")

    report.write_text(
        quality_json.dumps({
            "dataset_sha256": "incorrect-hash"
        })
    )

    monkeypatch.setattr(
        quality_sys,
        "argv",
        [
            "model_benchmark_quality",
            "--report",
            str(report),
            "--dataset",
            str(dataset),
            "--output",
            str(output),
        ],
    )

    with pytest.raises(
        ValueError,
        match="Dataset hash mismatch",
    ):
        quality.main()

    assert not output.exists()

@pytest.mark.parametrize(
    "eval_count, eval_duration, expected_throughput",
    [
        (128, 3200000000, 40.0),
        (128, 0, None),
        (None, None, None),
        (-1, 3200000000, None),
        (0, 3200000000, 0.0),
    ],
)
def test_benchmark_preserves_failed_generation_metadata(
    eval_count,
    eval_duration,
    expected_throughput,
):
    import io
    import json
    from unittest.mock import patch

    from pydantic import BaseModel
    from src.llm_client import LLMResponseError
    from evaluation.model_benchmark import (
        BenchmarkOllamaClient,
    )

    class VerificationSchema(BaseModel):
        answer: str

    client = BenchmarkOllamaClient(max_retries=0)

    payload = {
        "done": True,
        "done_reason": "length",
        "response": '{"answer": "Incomplete',
        "prompt_eval_count": 420,
        "eval_count": eval_count,
        "eval_duration": eval_duration,
    }

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=io.BytesIO(
            json.dumps(payload).encode("utf-8")
        ),
    ):
        with pytest.raises(
            LLMResponseError,
            match="generation limit",
        ):
            client._request(
                "Analyze the incident.",
                VerificationSchema,
            )

    assert len(client.request_metrics) == 1

    metrics = client.request_metrics[0]

    assert metrics["request_success"] is False
    assert metrics["schema_valid"] is None
    assert metrics["done_reason"] == "length"
    assert metrics["eval_count"] == eval_count
    assert metrics["eval_duration"] == eval_duration
    assert metrics["prompt_eval_count"] == 420

    assert (
        metrics["tokens_per_second"]
        == expected_throughput
    )

    assert metrics["error_type"] == "StructuredResponseError"
    assert metrics["request_latency_seconds"] >= 0
    assert "response" not in metrics
