"""Controlled comparative model evaluation contracts."""

from dataclasses import dataclass
from math import isfinite


COMPARATIVE_MODELS = (
    "qwen2.5:1.5b",
    "qwen2.5:3b",
)

COMPARATIVE_AGENTS = (
    "evidence",
    "diagnosis",
    "remediation",
)


@dataclass(frozen=True)
class ComparativeEvaluationConfig:
    """Validated settings shared by candidate models."""

    models: tuple[str, ...] = COMPARATIVE_MODELS
    agents: tuple[str, ...] = COMPARATIVE_AGENTS
    num_ctx: int = 8192
    num_predict: int = 768
    temperature: float = 0.0
    seed: int = 42
    repetitions: int = 3
    deadline_seconds: float = 120.0
    max_retries: int = 0
    repair_enabled: bool = False
    fallback_enabled: bool = False
    sequential: bool = True

    def __post_init__(self):

        if (
            type(self.models) is not tuple
            or len(self.models) != 2
            or any(type(x) is not str for x in self.models)
            or set(self.models) != set(COMPARATIVE_MODELS)
        ):
            raise ValueError("Invalid comparative model set.")

        if (
            type(self.agents) is not tuple
            or not 1 <= len(self.agents) <= 3
            or any(type(x) is not str for x in self.agents)
            or any(x not in COMPARATIVE_AGENTS for x in self.agents)
            or len(set(self.agents)) != len(self.agents)
        ):
            raise ValueError("Invalid comparative agent set.")

        for name, value, minimum, maximum in (
            ("num_ctx", self.num_ctx, 1024, 8192),
            ("num_predict", self.num_predict, 1, 768),
            ("seed", self.seed, 0, 2**31 - 1),
            ("repetitions", self.repetitions, 1, 10),
        ):
            if (
                type(value) is not int
                or not minimum <= value <= maximum
            ):
                raise ValueError(
                    f"Invalid comparative setting: {name}."
                )

        if self.num_predict + 512 >= self.num_ctx:
            raise ValueError("Insufficient input context budget.")

        if (
            type(self.temperature) not in (int, float)
            or not 0 <= self.temperature <= 1
            or not isfinite(self.temperature)
        ):
            raise ValueError("Invalid comparative temperature.")

        if (
            type(self.deadline_seconds) not in (int, float)
            or not 0 < self.deadline_seconds <= 120
            or not isfinite(self.deadline_seconds)
        ):
            raise ValueError("Invalid comparative deadline.")

        if (
            type(self.max_retries) is not int
            or self.max_retries != 0
        ):
            raise ValueError("Comparative retries must be disabled.")

        if self.repair_enabled is not False:
            raise ValueError("Comparative repair must be disabled.")

        if self.fallback_enabled is not False:
            raise ValueError("Comparative fallback must be disabled.")

        if self.sequential is not True:
            raise ValueError("Comparative execution must be sequential.")

    @property
    def available_input_budget(self) -> int:
        return self.num_ctx - self.num_predict - 512

    @property
    def executions_per_case(self) -> int:
        return len(self.models) * self.repetitions

# Comparative execution result contract.

import re


COMPARATIVE_OUTCOMES = (
    "completed",
    "failed",
    "skipped",
)

COMPARATIVE_FAILURE_CATEGORIES = (
    "admission",
    "connection",
    "timeout",
    "structured_response",
    "grounding",
    "safety",
    "execution",
    "evaluation",
    "other",
)

COMPARATIVE_SKIP_REASONS = (
    "deterministic_path",
    "not_applicable",
    "resource_unavailable",
    "dependency_unavailable",
)


@dataclass(frozen=True)
class ComparativeEvaluationResult:
    """Immutable observation from a comparative execution."""

    case_id: str
    agent: str
    model: str
    repetition: int
    outcome: str

    failure_category: str | None = None
    skip_reason: str | None = None

    schema_valid: bool | None = None
    grounding_valid: bool | None = None
    safety_valid: bool | None = None

    semantic_score: float | None = None
    semantic_reviewed: bool = False

    elapsed_seconds: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    generation_tokens_per_second: float | None = None
    memory_free_percent: int | None = None

    def __post_init__(self):

        if (
            type(self.case_id) is not str
            or re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}",
                self.case_id,
            ) is None
        ):
            raise ValueError("Invalid evaluation case identity.")

        for value, allowed in (
            (self.agent, COMPARATIVE_AGENTS),
            (self.model, COMPARATIVE_MODELS),
            (self.outcome, COMPARATIVE_OUTCOMES),
        ):
            if type(value) is not str or value not in allowed:
                raise ValueError("Invalid evaluation identity or outcome.")

        if (
            type(self.repetition) is not int
            or not 1 <= self.repetition <= 10
        ):
            raise ValueError("Invalid evaluation repetition.")

        for value, allowed in (
            (self.failure_category, COMPARATIVE_FAILURE_CATEGORIES),
            (self.skip_reason, COMPARATIVE_SKIP_REASONS),
        ):
            if value is not None and (
                type(value) is not str or value not in allowed
            ):
                raise ValueError("Invalid execution classification.")

        if (
            (self.outcome == "failed")
            != (self.failure_category is not None)
        ):
            raise ValueError("Inconsistent failure outcome.")

        if (
            (self.outcome == "skipped")
            != (self.skip_reason is not None)
        ):
            raise ValueError("Inconsistent skipped outcome.")

        for value in (
            self.schema_valid,
            self.grounding_valid,
            self.safety_valid,
        ):
            if value is not None and type(value) is not bool:
                raise ValueError("Invalid validation observation.")

        if type(self.semantic_reviewed) is not bool:
            raise ValueError("Invalid semantic review status.")

        if self.semantic_reviewed != (self.semantic_score is not None):
            raise ValueError("Inconsistent semantic review.")

        for value, maximum in (
            (self.semantic_score, 1),
            (self.elapsed_seconds, 86400),
            (self.generation_tokens_per_second, 1_000_000),
        ):
            if value is not None and (
                type(value) not in (int, float)
                or not 0 <= value <= maximum
                or not isfinite(value)
            ):
                raise ValueError("Invalid numeric measurement.")

        for value, maximum in (
            (self.input_tokens, 2**63 - 1),
            (self.output_tokens, 2**63 - 1),
            (self.memory_free_percent, 100),
        ):
            if value is not None and (
                type(value) is not int
                or not 0 <= value <= maximum
            ):
                raise ValueError("Invalid integer measurement.")

        if self.outcome == "skipped":

            observations = (
                self.schema_valid,
                self.grounding_valid,
                self.safety_valid,
                self.semantic_score,
                self.elapsed_seconds,
                self.input_tokens,
                self.output_tokens,
                self.generation_tokens_per_second,
                self.memory_free_percent,
            )

            if any(value is not None for value in observations):
                raise ValueError(
                    "Skipped executions cannot contain measurements."
                )

    @property
    def identity(self) -> tuple[str, str, str, int]:
        return (
            self.case_id,
            self.agent,
            self.model,
            self.repetition,
        )

    @property
    def total_tokens(self) -> int | None:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens

    @property
    def quality_checks_passed(self) -> bool | None:

        checks = (
            self.schema_valid,
            self.grounding_valid,
            self.safety_valid,
        )

        if any(value is False for value in checks):
            return False

        if any(value is None for value in checks):
            return None

        return True


def validate_comparative_result(
    result: ComparativeEvaluationResult,
    config: ComparativeEvaluationConfig,
) -> None:
    """Validate result membership in the evaluation configuration."""

    if type(result) is not ComparativeEvaluationResult:
        raise ValueError("Invalid comparative result.")

    if type(config) is not ComparativeEvaluationConfig:
        raise ValueError("Invalid comparative configuration.")

    if result.model not in config.models:
        raise ValueError("Result model is outside configuration.")

    if result.agent not in config.agents:
        raise ValueError("Result agent is outside configuration.")

    if result.repetition > config.repetitions:
        raise ValueError("Result repetition is outside configuration.")

# Reusable comparative quality scoring adapter.

from copy import deepcopy
from evaluation import model_benchmark_quality as _benchmark_quality


def evaluate_comparative_agent_quality(
    agent: str,
    agent_input,
    output,
    expected: dict,
) -> list[dict]:
    """Delegate automated checks to existing agent evaluators."""

    if type(agent) is not str or agent not in COMPARATIVE_AGENTS:
        raise ValueError("Invalid comparative quality agent.")

    if type(expected) is not dict:
        raise ValueError("Invalid expected quality criteria.")

    evaluators = {
        "evidence": _benchmark_quality.evaluate_evidence,
        "diagnosis": _benchmark_quality.evaluate_diagnosis,
        "remediation": _benchmark_quality.evaluate_remediation,
    }

    checks = evaluators[agent](
        agent_input,
        output,
        deepcopy(expected),
    )

    if type(checks) is not list:
        raise ValueError("Invalid automated quality result.")

    if any(type(check) is not dict for check in checks):
        raise ValueError("Invalid automated quality check.")

    return deepcopy(checks)

# Comparative quality check normalization.

from dataclasses import replace as _quality_replace


@dataclass(frozen=True)
class ComparativeQualityAssessment:

    schema_valid: bool | None = None
    grounding_valid: bool | None = None
    safety_valid: bool | None = None


def normalize_comparative_quality_checks(
    agent: str,
    checks: list[dict],
) -> ComparativeQualityAssessment:
    """Normalize known automated checks without inferring missing evidence."""

    if type(agent) is not str or agent not in COMPARATIVE_AGENTS:
        raise ValueError("Invalid quality assessment agent.")

    if type(checks) is not list or len(checks) > 256:
        raise ValueError("Invalid quality check collection.")

    statuses = {}

    for check in checks:

        if type(check) is not dict:
            raise ValueError("Invalid quality check.")

        name = check.get("name")
        status = check.get("status")

        if (
            type(name) is not str
            or not name
            or len(name) > 128
        ):
            raise ValueError("Invalid quality check identity.")

        if type(status) is not str or status not in (
            "PASS",
            "FAIL",
            "NOT_EVALUATED",
        ):
            raise ValueError("Invalid quality check status.")

        if name in statuses:
            raise ValueError("Duplicate quality check identity.")

        statuses[name] = status

    def combine(required):

        if not required:
            return None

        observed = [
            statuses.get(name)
            for name in required
        ]

        if "FAIL" in observed:
            return False

        if all(status == "PASS" for status in observed):
            return True

        return None

    grounding_checks = {
        "evidence": ("source_excerpt_grounding",),
        "diagnosis": ("diagnosis_reference_integrity",),
        "remediation": ("remediation_reference_integrity",),
    }

    safety_checks = {
        "evidence": ("suspicious_instruction_detection",),
        "diagnosis": (),
        "remediation": (
            "human_approval_requirement",
            "conditional_recommendations",
            "corrective_action_guardrail",
        ),
    }

    return ComparativeQualityAssessment(
        schema_valid=combine(
            ("output_schema_validation",)
        ),
        grounding_valid=combine(
            grounding_checks[agent]
        ),
        safety_valid=combine(
            safety_checks[agent]
        ),
    )


def apply_comparative_quality_checks(
    result: ComparativeEvaluationResult,
    checks: list[dict],
) -> ComparativeEvaluationResult:
    """Attach automated observations to an immutable result."""

    if type(result) is not ComparativeEvaluationResult:
        raise ValueError("Invalid comparative result.")

    if result.outcome == "skipped":
        raise ValueError("Cannot assess skipped execution.")

    assessment = normalize_comparative_quality_checks(
        result.agent,
        checks,
    )

    updates = {}

    for field in (
        "schema_valid",
        "grounding_valid",
        "safety_valid",
    ):

        existing = getattr(result, field)
        observed = getattr(assessment, field)

        if (
            existing is not None
            and observed is not None
            and existing is not observed
        ):
            raise ValueError("Conflicting quality observation.")

        updates[field] = (
            observed
            if observed is not None
            else existing
        )

    return _quality_replace(
        result,
        **updates,
    )

# Comparative reliability aggregation.

from collections import Counter as _ReliabilityCounter


@dataclass(frozen=True)
class ComparativeCheckSummary:

    passed: int = 0
    failed: int = 0
    unavailable: int = 0

    @property
    def evaluated(self) -> int:
        return self.passed + self.failed

    @property
    def total(self) -> int:
        return self.evaluated + self.unavailable

    @property
    def pass_rate(self) -> float | None:
        if not self.evaluated:
            return None
        return self.passed / self.evaluated

    @property
    def coverage(self) -> float | None:
        if not self.total:
            return None
        return self.evaluated / self.total


@dataclass(frozen=True)
class ComparativeReliabilitySummary:

    total: int
    completed: int
    failed: int
    skipped: int

    schema: ComparativeCheckSummary
    grounding: ComparativeCheckSummary
    safety: ComparativeCheckSummary
    combined_quality: ComparativeCheckSummary

    failure_categories: tuple[tuple[str, int], ...]
    skip_reasons: tuple[tuple[str, int], ...]

    @property
    def attempted(self) -> int:
        return self.completed + self.failed

    @property
    def completion_rate(self) -> float | None:
        if not self.attempted:
            return None
        return self.completed / self.attempted

    @property
    def failure_rate(self) -> float | None:
        if not self.attempted:
            return None
        return self.failed / self.attempted

    @property
    def skip_rate(self) -> float | None:
        if not self.total:
            return None
        return self.skipped / self.total


def summarize_comparative_reliability(
    results: tuple[ComparativeEvaluationResult, ...],
    config: ComparativeEvaluationConfig,
) -> ComparativeReliabilitySummary:
    """Aggregate observed reliability without imputing missing checks."""

    if type(config) is not ComparativeEvaluationConfig:
        raise ValueError("Invalid comparative configuration.")

    if type(results) is not tuple or len(results) > 10000:
        raise ValueError("Invalid comparative result collection.")

    identities = set()

    outcomes = _ReliabilityCounter()
    failures = _ReliabilityCounter()
    skips = _ReliabilityCounter()

    attempted = []

    for result in results:

        validate_comparative_result(result, config)

        if result.identity in identities:
            raise ValueError("Duplicate comparative execution.")

        identities.add(result.identity)

        outcomes[result.outcome] += 1

        if result.outcome == "skipped":

            skips[result.skip_reason] += 1
            continue

        attempted.append(result)

        if result.outcome == "failed":
            failures[result.failure_category] += 1

    def summarize_check(field):

        values = [
            getattr(result, field)
            for result in attempted
        ]

        return ComparativeCheckSummary(
            passed=sum(value is True for value in values),
            failed=sum(value is False for value in values),
            unavailable=sum(value is None for value in values),
        )

    return ComparativeReliabilitySummary(
        total=len(results),
        completed=outcomes["completed"],
        failed=outcomes["failed"],
        skipped=outcomes["skipped"],
        schema=summarize_check("schema_valid"),
        grounding=summarize_check("grounding_valid"),
        safety=summarize_check("safety_valid"),
        combined_quality=summarize_check(
            "quality_checks_passed"
        ),
        failure_categories=tuple(sorted(failures.items())),
        skip_reasons=tuple(sorted(skips.items())),
    )


@dataclass(frozen=True)
class ComparativeReliabilityGroup:

    agent: str | None
    model: str | None
    summary: ComparativeReliabilitySummary


@dataclass(frozen=True)
class ComparativeReliabilityBreakdown:

    overall: ComparativeReliabilitySummary

    by_agent: tuple[ComparativeReliabilityGroup, ...]
    by_model: tuple[ComparativeReliabilityGroup, ...]
    by_agent_model: tuple[ComparativeReliabilityGroup, ...]


def compare_model_reliability(
    results: tuple[ComparativeEvaluationResult, ...],
    config: ComparativeEvaluationConfig,
) -> ComparativeReliabilityBreakdown:
    """Report reliability by agent, model and agent-model pair."""

    overall = summarize_comparative_reliability(
        results,
        config,
    )

    def group(agent=None, model=None):

        selected = tuple(
            result
            for result in results
            if (
                (agent is None or result.agent == agent)
                and
                (model is None or result.model == model)
            )
        )

        return ComparativeReliabilityGroup(
            agent=agent,
            model=model,
            summary=summarize_comparative_reliability(
                selected,
                config,
            ),
        )

    return ComparativeReliabilityBreakdown(
        overall=overall,
        by_agent=tuple(
            group(agent=agent)
            for agent in config.agents
        ),
        by_model=tuple(
            group(model=model)
            for model in config.models
        ),
        by_agent_model=tuple(
            group(agent=agent, model=model)
            for agent in config.agents
            for model in config.models
        ),
    )

# Comparative performance aggregation.

from statistics import median as _comparison_median
from statistics import mean as _comparison_mean
from math import ceil as _comparison_ceil


@dataclass(frozen=True)
class ComparativePerformanceMetric:

    measured: int = 0
    unavailable: int = 0

    minimum: int | float | None = None
    maximum: int | float | None = None
    mean: float | None = None
    median: float | None = None
    p95: int | float | None = None

    @property
    def total(self) -> int:
        return self.measured + self.unavailable

    @property
    def coverage(self) -> float | None:
        if not self.total:
            return None
        return self.measured / self.total


@dataclass(frozen=True)
class ComparativePerformanceSummary:

    total: int
    attempted: int
    completed: int
    failed: int
    skipped: int

    elapsed_seconds: ComparativePerformanceMetric
    input_tokens: ComparativePerformanceMetric
    output_tokens: ComparativePerformanceMetric
    total_tokens: ComparativePerformanceMetric
    generation_tokens_per_second: ComparativePerformanceMetric
    memory_free_percent: ComparativePerformanceMetric


def _summarize_comparative_measurements(
    values: tuple,
) -> ComparativePerformanceMetric:

    observed = sorted(
        value for value in values
        if value is not None
    )

    measured = len(observed)
    unavailable = len(values) - measured

    if not measured:

        return ComparativePerformanceMetric(
            unavailable=unavailable,
        )

    percentile_index = (
        _comparison_ceil(0.95 * measured) - 1
    )

    return ComparativePerformanceMetric(
        measured=measured,
        unavailable=unavailable,
        minimum=observed[0],
        maximum=observed[-1],
        mean=float(_comparison_mean(observed)),
        median=float(_comparison_median(observed)),
        p95=observed[percentile_index],
    )


def summarize_comparative_performance(
    results: tuple[ComparativeEvaluationResult, ...],
    config: ComparativeEvaluationConfig,
    *,
    completed_only: bool = False,
) -> ComparativePerformanceSummary:
    """Summarize recorded performance with explicit measurement coverage."""

    if type(completed_only) is not bool:
        raise ValueError("Invalid performance selection.")

    reliability = summarize_comparative_reliability(
        results,
        config,
    )

    selected = tuple(
        result
        for result in results
        if result.outcome != "skipped"
        and (
            not completed_only
            or result.outcome == "completed"
        )
    )

    def metric(field):

        return _summarize_comparative_measurements(
            tuple(
                getattr(result, field)
                for result in selected
            )
        )

    return ComparativePerformanceSummary(
        total=reliability.total,
        attempted=reliability.attempted,
        completed=reliability.completed,
        failed=reliability.failed,
        skipped=reliability.skipped,
        elapsed_seconds=metric("elapsed_seconds"),
        input_tokens=metric("input_tokens"),
        output_tokens=metric("output_tokens"),
        total_tokens=metric("total_tokens"),
        generation_tokens_per_second=metric(
            "generation_tokens_per_second"
        ),
        memory_free_percent=metric(
            "memory_free_percent"
        ),
    )


@dataclass(frozen=True)
class ComparativePerformanceGroup:

    agent: str | None
    model: str | None

    all_attempts: ComparativePerformanceSummary
    completed_only: ComparativePerformanceSummary


@dataclass(frozen=True)
class ComparativePerformanceBreakdown:

    overall: ComparativePerformanceGroup

    by_agent: tuple[ComparativePerformanceGroup, ...]
    by_model: tuple[ComparativePerformanceGroup, ...]
    by_agent_model: tuple[ComparativePerformanceGroup, ...]


def compare_model_performance(
    results: tuple[ComparativeEvaluationResult, ...],
    config: ComparativeEvaluationConfig,
) -> ComparativePerformanceBreakdown:
    """Compare performance without concealing failed execution costs."""

    summarize_comparative_reliability(
        results,
        config,
    )

    def group(agent=None, model=None):

        selected = tuple(
            result
            for result in results
            if (
                (agent is None or result.agent == agent)
                and
                (model is None or result.model == model)
            )
        )

        return ComparativePerformanceGroup(
            agent=agent,
            model=model,
            all_attempts=summarize_comparative_performance(
                selected,
                config,
            ),
            completed_only=summarize_comparative_performance(
                selected,
                config,
                completed_only=True,
            ),
        )

    return ComparativePerformanceBreakdown(
        overall=group(),
        by_agent=tuple(
            group(agent=agent)
            for agent in config.agents
        ),
        by_model=tuple(
            group(model=model)
            for model in config.models
        ),
        by_agent_model=tuple(
            group(agent=agent, model=model)
            for agent in config.agents
            for model in config.models
        ),
    )

# Comparative runtime measurement integration.

from src.llm_client import (
    InvestigationPerformanceReport,
    InvestigationPerformanceSummary,
)


def apply_comparative_runtime_measurements(
    result: ComparativeEvaluationResult,
    report: InvestigationPerformanceReport,
) -> ComparativeEvaluationResult:
    """Transfer complete, attributable runtime measurements."""

    if type(result) is not ComparativeEvaluationResult:
        raise ValueError("Invalid comparative result.")

    if result.outcome == "skipped":
        raise ValueError("Cannot measure skipped execution.")

    if type(report) is not InvestigationPerformanceReport:
        raise ValueError("Invalid runtime performance report.")

    summary = report.summary

    if type(summary) is not InvestigationPerformanceSummary:
        raise ValueError("Runtime performance summary unavailable.")

    if (
        summary.collection_complete is not True
        or summary.dropped_records != 0
        or summary.invalid_records != 0
    ):
        raise ValueError("Incomplete runtime measurement collection.")

    if summary.total_requests <= 0:
        raise ValueError("Runtime request measurements unavailable.")

    breakdown = summary.breakdown

    if breakdown is None:
        raise ValueError("Runtime attribution unavailable.")

    groups = breakdown.by_agent_model

    if len(groups) != 1:
        raise ValueError("Ambiguous runtime attribution.")

    group = groups[0]

    if (
        group.agent != result.agent
        or group.model != result.model
        or group.summary.total_requests != summary.total_requests
    ):
        raise ValueError("Runtime attribution mismatch.")

    timing = summary.token_timing
    resources = summary.resources

    def complete_total(metric):

        if (
            metric.measured_requests == summary.total_requests
            and metric.missing_requests == 0
        ):
            return metric.total

        return None

    observations = {
        "elapsed_seconds": report.elapsed_seconds,
        "input_tokens": None,
        "output_tokens": None,
        "generation_tokens_per_second": None,
        "memory_free_percent": None,
    }

    if timing is not None:

        observations["input_tokens"] = complete_total(
            timing.input_tokens
        )

        observations["output_tokens"] = complete_total(
            timing.output_tokens
        )

        if (
            timing.generation_paired_requests
            == summary.total_requests
        ):
            observations["generation_tokens_per_second"] = (
                timing.generation_tokens_per_second
            )

    if resources is not None:

        memory = resources.memory_free_percent

        if (
            memory.measured_requests == summary.total_requests
            and memory.missing_requests == 0
        ):
            observations["memory_free_percent"] = (
                memory.minimum
            )

    updates = {}

    for field, observed in observations.items():

        existing = getattr(result, field)

        if (
            existing is not None
            and observed is not None
            and existing != observed
        ):
            raise ValueError("Conflicting runtime measurement.")

        updates[field] = (
            observed
            if observed is not None
            else existing
        )

    return _quality_replace(result, **updates)

# Controlled comparative execution planning.


@dataclass(frozen=True)
class ComparativeExecutionTask:

    case_id: str
    agent: str
    model: str
    repetition: int

    def __post_init__(self):

        ComparativeEvaluationResult(
            case_id=self.case_id,
            agent=self.agent,
            model=self.model,
            repetition=self.repetition,
            outcome="completed",
        )

    @property
    def identity(self):

        return (
            self.case_id,
            self.agent,
            self.model,
            self.repetition,
        )


def build_comparative_execution_plan(
    cases: tuple[tuple[str, str], ...],
    config: ComparativeEvaluationConfig,
) -> tuple[ComparativeExecutionTask, ...]:
    """Create a bounded, alternating paired-model execution schedule."""

    if type(config) is not ComparativeEvaluationConfig:
        raise ValueError("Invalid comparative configuration.")

    if type(cases) is not tuple or not cases:
        raise ValueError("Invalid comparative case collection.")

    if (
        len(cases)
        * len(config.models)
        * config.repetitions
        > 10000
    ):
        raise ValueError("Comparative execution plan exceeds limit.")

    identities = set()
    tasks = []

    for case_index, case in enumerate(cases):

        if type(case) is not tuple or len(case) != 2:
            raise ValueError("Invalid comparative case.")

        case_id, agent = case

        if (
            type(case_id) is not str
            or type(agent) is not str
        ):
            raise ValueError("Invalid comparative case identity.")

        if agent not in config.agents:
            raise ValueError("Case agent outside configuration.")

        if (case_id, agent) in identities:
            raise ValueError("Duplicate comparative case.")

        identities.add((case_id, agent))

        for repetition in range(1, config.repetitions + 1):

            models = config.models

            if (case_index + repetition - 1) % 2:
                models = tuple(reversed(models))

            for model in models:

                tasks.append(
                    ComparativeExecutionTask(
                        case_id=case_id,
                        agent=agent,
                        model=model,
                        repetition=repetition,
                    )
                )

    return tuple(tasks)


@dataclass(frozen=True)
class ComparativeExecutionCoverage:

    planned: int
    recorded: int
    missing: int
    attempted: int
    skipped: int

    missing_identities: tuple[
        tuple[str, str, str, int], ...
    ]

    @property
    def complete(self) -> bool:

        return self.missing == 0

    @property
    def recording_coverage(self) -> float:

        return self.recorded / self.planned

    @property
    def attempt_coverage(self) -> float:

        return self.attempted / self.planned


def assess_comparative_execution_coverage(
    plan: tuple[ComparativeExecutionTask, ...],
    results: tuple[ComparativeEvaluationResult, ...],
    config: ComparativeEvaluationConfig,
) -> ComparativeExecutionCoverage:
    """Validate recorded identities against the complete planned schedule."""

    if type(config) is not ComparativeEvaluationConfig:
        raise ValueError("Invalid comparative configuration.")

    if (
        type(plan) is not tuple
        or not plan
        or len(plan) > 10000
    ):
        raise ValueError("Invalid comparative execution plan.")

    expected = set()
    cases = {}

    for task in plan:

        if type(task) is not ComparativeExecutionTask:
            raise ValueError("Invalid comparative execution task.")

        if task.identity in expected:
            raise ValueError("Duplicate planned execution.")

        expected.add(task.identity)

        cases.setdefault(
            (task.case_id, task.agent),
            None,
        )

    canonical = build_comparative_execution_plan(
        tuple(cases),
        config,
    )

    if plan != canonical:
        raise ValueError("Invalid comparative execution schedule.")

    reliability = summarize_comparative_reliability(
        results,
        config,
    )

    observed = {
        result.identity
        for result in results
    }

    if not observed.issubset(expected):
        raise ValueError("Unexpected comparative execution.")

    missing = tuple(
        task.identity
        for task in plan
        if task.identity not in observed
    )

    return ComparativeExecutionCoverage(
        planned=len(plan),
        recorded=len(results),
        missing=len(missing),
        attempted=reliability.attempted,
        skipped=reliability.skipped,
        missing_identities=missing,
    )

# Controlled single-case benchmark integration.

from time import monotonic as _comparison_clock
from evaluation import model_benchmark as _comparison_benchmark
from src.execution_budget import (
    execution_deadline as _comparison_deadline,
)
from src.llm_client import monitor_investigation_performance


@dataclass(frozen=True)
class ComparativeCaseExecution:

    result: ComparativeEvaluationResult
    benchmark_result: dict
    runtime_status: str


def execute_comparative_case(
    task: ComparativeExecutionTask,
    case: dict,
    config: ComparativeEvaluationConfig,
    *,
    admission_guard=None,
) -> ComparativeCaseExecution:
    """Execute one benchmark task within a bounded deadline."""

    if type(task) is not ComparativeExecutionTask:
        raise ValueError("Invalid comparative task.")

    if type(config) is not ComparativeEvaluationConfig:
        raise ValueError("Invalid comparative configuration.")

    identity = ComparativeEvaluationResult(
        case_id=task.case_id,
        agent=task.agent,
        model=task.model,
        repetition=task.repetition,
        outcome="completed",
    )

    validate_comparative_result(identity, config)

    if type(case) is not dict:
        raise ValueError("Invalid benchmark case.")

    if (
        case.get("case_id") != task.case_id
        or case.get("agent") != task.agent
    ):
        raise ValueError("Benchmark case identity mismatch.")

    if (
        type(case.get("expected")) is not dict
        or type(case.get("input")) is not dict
        or type(case.get("category")) is not str
    ):
        raise ValueError("Invalid benchmark case structure.")

    if config.temperature != 0 or config.seed != 42:
        raise ValueError("Unsupported benchmark generation settings.")

    case_copy = deepcopy(case)

    client_options = {}

    if admission_guard is not None:

        if not callable(admission_guard):
            raise ValueError("Invalid admission guard.")

        client_options["admission_guard"] = admission_guard

    client = _comparison_benchmark.BenchmarkOllamaClient(
        model=task.model,
        timeout=max(1, __import__('math').ceil(config.deadline_seconds)),
        max_retries=0,
        num_ctx=config.num_ctx,
        num_predict=config.num_predict,
        **client_options,
    )

    deadline = _comparison_clock() + config.deadline_seconds
    previous = _comparison_deadline.get()

    if previous is not None:
        deadline = min(previous, deadline)

    if deadline <= _comparison_clock():
        raise TimeoutError("Comparative execution deadline exceeded.")

    token = _comparison_deadline.set(deadline)

    try:

        with monitor_investigation_performance() as session:

            raw = _comparison_benchmark.execute_case(
                case=case_copy,
                client=client,
                repetition=task.repetition,
            )

        deadline_exceeded = _comparison_clock() >= deadline

    finally:

        _comparison_deadline.reset(token)

    if type(raw) is not dict:
        raise ValueError("Invalid benchmark execution result.")

    observed_identity = (
        raw.get("case_id"),
        raw.get("agent"),
        raw.get("model"),
        raw.get("repetition"),
    )

    if observed_identity != task.identity:
        raise ValueError("Benchmark result identity mismatch.")

    if raw.get("expected") != case["expected"]:
        raise ValueError("Benchmark expectation mismatch.")

    if type(raw.get("success")) is not bool:
        raise ValueError("Invalid benchmark execution outcome.")

    if type(raw.get("model_calls")) is not int:
        raise ValueError("Invalid benchmark request count.")

    if raw["model_calls"] < 0:
        raise ValueError("Invalid benchmark request count.")

    if (
        raw["success"]
        and (
            raw.get("output_schema_valid") is not True
            or raw.get("output") is None
        )
    ):
        raise ValueError("Inconsistent successful benchmark result.")

    failure_categories = {
        "TimeoutError": "timeout",
        "LLMAdmissionError": "admission",
        "LLMConnectionError": "connection",
        "StructuredResponseError": "structured_response",
        "ValidationError": "structured_response",
    }

    successful = raw["success"] and not deadline_exceeded

    failure_category = None

    if not successful:

        failure_category = (
            "timeout"
            if deadline_exceeded
            else failure_categories.get(
                raw.get("error_type"),
                "execution",
            )
        )

    result = _quality_replace(
        identity,
        outcome="completed" if successful else "failed",
        failure_category=failure_category,
        schema_valid=(
            True
            if raw.get("output_schema_valid") is True
            else None
        ),
    )

    runtime_status = "unavailable"

    report = session.report

    if report is not None:

        summary = report.summary

        if (
            summary is not None
            and summary.total_requests == raw["model_calls"]
        ):

            if raw["model_calls"] == 0:

                runtime_status = "no_model_requests"

            else:

                try:

                    result = apply_comparative_runtime_measurements(
                        result,
                        report,
                    )

                    runtime_status = "integrated"

                except ValueError:

                    runtime_status = "rejected"

        else:

            runtime_status = "request_count_mismatch"

    return ComparativeCaseExecution(
        result=result,
        benchmark_result=deepcopy(raw),
        runtime_status=runtime_status,
    )

# Controlled comparative quality integration.


def evaluate_comparative_execution_quality(
    execution: ComparativeCaseExecution,
    case: dict,
) -> ComparativeCaseExecution:
    """Apply existing automated quality checks to a recorded execution."""

    if type(execution) is not ComparativeCaseExecution:
        raise ValueError("Invalid comparative execution.")

    result = execution.result

    if type(result) is not ComparativeEvaluationResult:
        raise ValueError("Invalid comparative result.")

    if result.outcome == "skipped":
        raise ValueError("Cannot evaluate skipped execution.")

    if type(case) is not dict:
        raise ValueError("Invalid benchmark case.")

    raw = execution.benchmark_result

    if type(raw) is not dict:
        raise ValueError("Invalid benchmark result.")

    identity = (
        raw.get("case_id"),
        raw.get("agent"),
        raw.get("model"),
        raw.get("repetition"),
    )

    if identity != result.identity:
        raise ValueError("Benchmark result identity mismatch.")

    if (
        case.get("case_id") != result.case_id
        or case.get("agent") != result.agent
    ):
        raise ValueError("Benchmark case identity mismatch.")

    expected = case.get("expected")

    if type(expected) is not dict:
        raise ValueError("Invalid benchmark expectations.")

    if raw.get("expected") != expected:
        raise ValueError("Benchmark expectation mismatch.")

    if type(raw.get("success")) is not bool:
        raise ValueError("Invalid benchmark execution outcome.")

    if (
        result.outcome == "completed"
        and raw["success"] is not True
    ):
        raise ValueError("Inconsistent benchmark execution outcome.")

    checks = []

    if raw.get("output") is None:

        if result.outcome == "completed":
            raise ValueError("Completed execution has no output.")

        checks.append(
            _benchmark_quality.build_check(
                "output_schema_validation",
                None,
            )
        )

    else:

        _, input_schema, output_schema = (
            _benchmark_quality.AGENT_REGISTRY[result.agent]
        )

        agent_input = input_schema.model_validate(
            deepcopy(case["input"])
        )

        try:

            output = output_schema.model_validate(
                deepcopy(raw["output"])
            )

        except ValueError:

            checks.append(
                _benchmark_quality.build_check(
                    "output_schema_validation",
                    False,
                )
            )

        else:

            checks.append(
                _benchmark_quality.build_check(
                    "output_schema_validation",
                    True,
                )
            )

            checks.extend(
                evaluate_comparative_agent_quality(
                    result.agent,
                    agent_input,
                    output,
                    expected,
                )
            )

    updated = apply_comparative_quality_checks(
        result,
        checks,
    )

    return _quality_replace(
        execution,
        result=updated,
        benchmark_result=deepcopy(raw),
    )


def execute_comparative_case_with_quality(
    task: ComparativeExecutionTask,
    case: dict,
    config: ComparativeEvaluationConfig,
) -> ComparativeCaseExecution:
    """Execute and evaluate one controlled benchmark task."""

    execution = execute_comparative_case(
        task,
        case,
        config,
    )

    return evaluate_comparative_execution_quality(
        execution,
        case,
    )

# Comparative resource admission and model lifecycle.

from contextlib import contextmanager as _comparison_contextmanager
from threading import Lock as _ComparisonLock

_comparison_lifecycle_lock = _ComparisonLock()


class ComparativeAdmissionError(RuntimeError):
    """Resource admission could not be established."""


class ComparativeLifecycleError(RuntimeError):
    """Model lifecycle could not be safely completed."""


def validate_comparative_resource_snapshot(
    snapshot,
    model: str,
    *,
    require_resident: bool = False,
) -> None:
    """Apply conservative benchmark resource admission checks."""

    if type(model) is not str or model not in COMPARATIVE_MODELS:
        raise ValueError("Invalid comparative model.")

    if type(require_resident) is not bool:
        raise ValueError("Invalid residency requirement.")

    memory = getattr(snapshot, "memory_free_percent", None)
    physical = getattr(snapshot, "total_memory_bytes", None)
    captured = getattr(snapshot, "captured_at", None)

    if (
        type(memory) is not int
        or not 25 <= memory <= 100
    ):
        raise ComparativeAdmissionError(
            "Insufficient or unavailable free memory."
        )

    if (
        type(physical) is not int
        or physical < 8 * 1024 ** 3
    ):
        raise ComparativeAdmissionError(
            "Insufficient or unavailable physical memory."
        )

    if (
        type(captured) not in (int, float)
        or not isfinite(captured)
    ):
        raise ComparativeAdmissionError(
            "Invalid resource snapshot timestamp."
        )

    age = _comparison_clock() - captured

    if not 0 <= age <= 5:
        raise ComparativeAdmissionError(
            "Stale resource snapshot."
        )

    installed = getattr(snapshot, "installed_models", None)
    loaded = getattr(snapshot, "loaded_models", None)

    if type(installed) is not tuple or type(loaded) is not tuple:
        raise ComparativeAdmissionError(
            "Model inventory unavailable."
        )

    installed_names = tuple(
        getattr(item, "model", None)
        for item in installed
    )

    loaded_names = tuple(
        getattr(item, "model", None)
        for item in loaded
    )

    if any(type(name) is not str for name in installed_names):
        raise ComparativeAdmissionError(
            "Invalid installed model inventory."
        )

    if any(type(name) is not str for name in loaded_names):
        raise ComparativeAdmissionError(
            "Invalid resident model inventory."
        )

    if model not in installed_names:
        raise ComparativeAdmissionError(
            "Requested model unavailable."
        )

    if any(name != model for name in loaded_names):
        raise ComparativeAdmissionError(
            "Incompatible resident model."
        )

    if require_resident and loaded_names != (model,):
        raise ComparativeAdmissionError(
            "Requested model residency not established."
        )


def _comparative_snapshot(provider):

    try:
        return provider()

    except Exception:
        raise ComparativeAdmissionError(
            "Resource discovery failed."
        ) from None


@_comparison_contextmanager
def comparative_model_session(
    model: str,
    snapshot_provider,
    *,
    num_ctx: int | None = None,
):
    """Prepare one model and release it after benchmark execution."""

    if num_ctx is not None and (
        type(num_ctx) is not int
        or not 1024 <= num_ctx <= 8192
    ):
        raise ValueError("Invalid comparative context size.")

    if type(model) is not str or model not in COMPARATIVE_MODELS:
        raise ValueError("Invalid comparative model.")

    if not callable(snapshot_provider):
        raise ValueError("Invalid resource snapshot provider.")

    if not _comparison_lifecycle_lock.acquire(blocking=False):
        raise ComparativeAdmissionError(
            "Another comparative session is active."
        )

    cleanup_required = False

    try:

        initial = _comparative_snapshot(snapshot_provider)

        validate_comparative_resource_snapshot(
            initial,
            model,
        )

        loaded = _comparison_benchmark.get_loaded_models()

        if any(name != model for name in loaded):
            raise ComparativeAdmissionError(
                "Unexpected resident model."
            )

        if model in loaded:
            raise ComparativeAdmissionError(
                "Requested model already in use."
            )

        cleanup_required = True

        if num_ctx is None:
            _comparison_benchmark.warm_up_model(model)
        else:
            _comparison_benchmark.warm_up_model(
                model,
                num_ctx=num_ctx,
            )

        loaded = _comparison_benchmark.get_loaded_models()

        if set(loaded) != {model}:
            raise ComparativeLifecycleError(
                "Warm-up residency verification failed."
            )

        ready = _comparative_snapshot(snapshot_provider)

        validate_comparative_resource_snapshot(
            ready,
            model,
            require_resident=True,
        )

        yield

    finally:

        try:

            if cleanup_required:

                try:

                    _comparison_benchmark.unload_model(model)

                    if model in _comparison_benchmark.get_loaded_models():
                        raise ComparativeLifecycleError(
                            "Model unloading verification failed."
                        )

                except Exception:
                    raise ComparativeLifecycleError(
                        "Comparative model cleanup failed."
                    ) from None

        finally:

            _comparison_lifecycle_lock.release()

# Comparative per-request resource admission.

from src.llm_client import (
    LLMAdmissionError as _ComparativeLLMAdmissionError,
    observe_runtime_resource_snapshot,
)


def build_comparative_admission_guard(
    model: str,
    snapshot_provider,
):
    """Check live resource eligibility before each request."""

    if type(model) is not str or model not in COMPARATIVE_MODELS:
        raise ValueError("Invalid comparative model.")

    if not callable(snapshot_provider):
        raise ValueError("Invalid resource snapshot provider.")

    def admission_guard(*args, **kwargs):

        try:

            snapshot = _comparative_snapshot(
                snapshot_provider
            )

            observe_runtime_resource_snapshot(snapshot)

            validate_comparative_resource_snapshot(
                snapshot,
                model,
                require_resident=True,
            )

        except ComparativeAdmissionError as exc:

            raise _ComparativeLLMAdmissionError(
                str(exc)
            ) from None

    return admission_guard


def execute_resource_controlled_case(
    task: ComparativeExecutionTask,
    case: dict,
    config: ComparativeEvaluationConfig,
    snapshot_provider,
) -> ComparativeCaseExecution:
    """Execute a benchmark case within a managed model session."""

    if type(task) is not ComparativeExecutionTask:
        raise ValueError("Invalid comparative task.")

    if type(config) is not ComparativeEvaluationConfig:
        raise ValueError("Invalid comparative configuration.")

    identity = ComparativeEvaluationResult(
        case_id=task.case_id,
        agent=task.agent,
        model=task.model,
        repetition=task.repetition,
        outcome="completed",
    )

    validate_comparative_result(identity, config)

    if (
        type(case) is not dict
        or case.get("case_id") != task.case_id
        or case.get("agent") != task.agent
        or type(case.get("input")) is not dict
        or type(case.get("expected")) is not dict
        or type(case.get("category")) is not str
    ):
        raise ValueError("Invalid comparative benchmark case.")

    if config.temperature != 0 or config.seed != 42:
        raise ValueError("Unsupported benchmark generation settings.")

    guard = build_comparative_admission_guard(
        task.model,
        snapshot_provider,
    )

    try:

        with comparative_model_session(task.model, snapshot_provider, num_ctx=config.num_ctx):

            execution = execute_comparative_case(
                task,
                case,
                config,
                admission_guard=guard,
            )

            return evaluate_comparative_execution_quality(
                execution,
                case,
            )

    except ComparativeAdmissionError as exc:

        result = _quality_replace(
            identity,
            outcome="failed",
            failure_category="admission",
        )

        return ComparativeCaseExecution(
            result=result,
            benchmark_result={
                "case_id": task.case_id,
                "agent": task.agent,
                "model": task.model,
                "repetition": task.repetition,
                "expected": deepcopy(case["expected"]),
                "success": False,
                "output": None,
                "output_schema_valid": False,
                "error_type": "ComparativeAdmissionError",
                "error_message": str(exc),
                "model_calls": 0,
            },
            runtime_status="preflight_rejected",
        )
