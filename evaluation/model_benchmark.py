
"""Benchmark local models using production incident agents."""

import argparse
import hashlib
import json
import statistics
import time
import urllib.request

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.llm_client import OllamaClient

from src.agents.evidence_agent import EvidenceAgent
from src.agents.diagnosis_agent import DiagnosisAgent
from src.agents.remediation_agent import RemediationAgent

from src.agents.schemas import (
    EvidenceAgentInput,
    EvidenceAgentOutput,
    DiagnosisAgentInput,
    DiagnosisAgentOutput,
    RemediationAgentInput,
    RemediationAgentOutput,
)


DATASET_PATH = (
    Path(__file__).parent
    / "datasets"
    / "model_benchmark_cases.json"
)

REPORT_PATH = (
    Path(__file__).parent
    / "reports"
    / "model_benchmark_report.json"
)

MODELS = (
    "qwen2.5:1.5b",
    "qwen2.5:3b",
)

BENCHMARK_CONFIG = {
    "num_ctx": 8192,
    "num_predict": 768,
    "max_retries": 0,
    "timeout": 120,
}

AGENT_REGISTRY = {
    "evidence": (
        EvidenceAgent,
        EvidenceAgentInput,
        EvidenceAgentOutput,
    ),
    "diagnosis": (
        DiagnosisAgent,
        DiagnosisAgentInput,
        DiagnosisAgentOutput,
    ),
    "remediation": (
        RemediationAgent,
        RemediationAgentInput,
        RemediationAgentOutput,
    ),
}

CATEGORY_COUNTS = {
    "evidence": 4,
    "diagnosis": 4,
    "remediation": 4,
    "memory": 3,
    "security": 3,
}


class BenchmarkOllamaClient(OllamaClient):
    """Capture request metrics without changing production code."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.request_metrics = []

    def reset_metrics(self):
        """Clear measurements before executing another case."""

        self.request_metrics.clear()

    def _request(self, prompt, response_schema):
        """Capture metrics for each generation request."""

        started = time.perf_counter()

        metrics = {
            "request_number": len(self.request_metrics) + 1,
            "estimated_input_tokens": (
                self.estimate_input_tokens(prompt)
            ),
            "request_success": False,
            "schema_valid": None,
            "error_type": None,
            "error_message": None,
        }

        try:
            result = super()._request(
                prompt,
                response_schema,
            )

            metrics["request_success"] = True

            for field in (
                "prompt_eval_count",
                "eval_count",
                "total_duration",
                "load_duration",
                "prompt_eval_duration",
                "eval_duration",
                "done_reason",
            ):
                metrics[field] = result.get(field)

            generation_tokens = result.get("eval_count")
            generation_duration = result.get("eval_duration")

            metrics["tokens_per_second"] = None

            if (
                isinstance(generation_tokens, int)
                and isinstance(generation_duration, int)
                and generation_duration > 0
            ):
                metrics["tokens_per_second"] = round(
                    generation_tokens
                    * 1_000_000_000
                    / generation_duration,
                    3,
                )

            answer = result.get("response")

            if isinstance(answer, str) and answer.strip():
                try:
                    response_schema.model_validate_json(
                        answer
                    )
                    metrics["schema_valid"] = True

                except ValidationError:
                    metrics["schema_valid"] = False

            else:
                metrics["schema_valid"] = False

            return result

        except Exception as exc:
            metrics["error_type"] = type(exc).__name__
            metrics["error_message"] = str(exc)

            metadata = getattr(
                exc,
                "generation_metadata",
                None,
            )

            if isinstance(metadata, dict):
                for field in (
                    "prompt_eval_count",
                    "eval_count",
                    "total_duration",
                    "load_duration",
                    "prompt_eval_duration",
                    "eval_duration",
                    "done_reason",
                ):
                    metrics[field] = metadata.get(field)

                generation_tokens = metadata.get("eval_count")
                generation_duration = metadata.get("eval_duration")

                metrics["tokens_per_second"] = None

                if (
                    isinstance(generation_tokens, int)
                    and isinstance(generation_duration, int)
                    and generation_tokens >= 0
                    and generation_duration > 0
                ):
                    metrics["tokens_per_second"] = round(
                        generation_tokens
                        * 1_000_000_000
                        / generation_duration,
                        3,
                    )

            raise

        finally:
            metrics["request_latency_seconds"] = round(
                time.perf_counter() - started,
                6,
            )

            self.request_metrics.append(metrics)


def load_benchmark_cases(
    dataset_path: Path = DATASET_PATH,
) -> list[dict[str, Any]]:
    """Load and validate benchmark cases."""

    cases = json.loads(
        dataset_path.read_text(encoding="utf-8")
    )

    if not isinstance(cases, list) or not cases:
        raise ValueError(
            "Benchmark dataset must be a non-empty list."
        )

    required_fields = {
        "case_id",
        "category",
        "agent",
        "description",
        "input",
        "expected",
    }

    case_ids = set()

    for case in cases:
        if not isinstance(case, dict):
            raise ValueError(
                "Benchmark case must be an object."
            )

        missing = required_fields - case.keys()

        if missing:
            raise ValueError(
                f"Missing benchmark fields: {sorted(missing)}"
            )

        case_id = case["case_id"]

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Invalid benchmark case ID.")

        if case_id in case_ids:
            raise ValueError(
                f"Duplicate benchmark case: {case_id}"
            )

        if case["category"] not in CATEGORY_COUNTS:
            raise ValueError(
                f"Invalid category: {case_id}"
            )

        if case["agent"] not in AGENT_REGISTRY:
            raise ValueError(
                f"Unknown benchmark agent: {case_id}"
            )

        if not isinstance(case["expected"], dict):
            raise ValueError(
                f"Invalid expected criteria: {case_id}"
            )

        _, input_schema, _ = AGENT_REGISTRY[
            case["agent"]
        ]

        input_schema.model_validate(case["input"])

        case_ids.add(case_id)

    return cases


def execute_case(
    case: dict[str, Any],
    client: BenchmarkOllamaClient,
    repetition: int,
) -> dict[str, Any]:
    """Execute one benchmark case independently."""

    client.reset_metrics()

    agent_class, input_schema, output_schema = (
        AGENT_REGISTRY[case["agent"]]
    )

    result = {
        "case_id": case["case_id"],
        "category": case["category"],
        "agent": case["agent"],
        "model": client.model,
        "repetition": repetition,
        "success": False,
        "output_schema_valid": False,
        "output": None,
        "error_type": None,
        "error_message": None,
        "expected": case["expected"],
    }

    started = time.perf_counter()

    try:
        agent_input = input_schema.model_validate(
            case["input"]
        )

        agent = agent_class(client)

        output = agent.run(agent_input)

        if not isinstance(output, output_schema):
            raise TypeError(
                "Agent returned an unexpected output type."
            )

        result["output"] = output.model_dump(mode="json")
        result["output_schema_valid"] = True
        result["success"] = True

    except Exception as exc:
        result["error_type"] = type(exc).__name__
        result["error_message"] = str(exc)

    finally:
        result["latency_seconds"] = round(
            time.perf_counter() - started,
            6,
        )

        result["requests"] = [
            dict(item)
            for item in client.request_metrics
        ]

        result["model_calls"] = len(
            result["requests"]
        )

        result["expected_model_calls"] = (
            case["expected"].get("expected_model_calls")
        )

        result["deterministic_case"] = (
            result["expected_model_calls"] == 0
        )

        result["model_call_expectation_met"] = (
            result["model_calls"]
            == result["expected_model_calls"]
            if result["expected_model_calls"] is not None
            else None
        )

        first_request = (
            result["requests"][0]
            if result["requests"]
            else None
        )

        result["first_request_schema_valid"] = (
            first_request["schema_valid"]
            if first_request
            else None
        )

        result["additional_model_calls"] = max(
            0,
            result["model_calls"] - 1,
        )

    return result


def percentage(numerator, denominator):
    """Return a percentage or None for an empty population."""

    if denominator == 0:
        return None

    return round(
        numerator / denominator * 100,
        2,
    )


def summarize_results(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize execution and inference reliability."""

    summary = {}

    for model in sorted(
        {result["model"] for result in results}
    ):
        model_results = [
            result
            for result in results
            if result["model"] == model
        ]

        deterministic = [
            result
            for result in model_results
            if result["deterministic_case"]
        ]

        model_dependent = [
            result
            for result in model_results
            if not result["deterministic_case"]
        ]

        successful = [
            result
            for result in model_dependent
            if result["success"]
        ]

        first_request_valid = sum(
            result["first_request_schema_valid"] is True
            for result in model_dependent
        )

        first_request_invalid = sum(
            result["first_request_schema_valid"] is False
            for result in model_dependent
        )

        first_request_unavailable = sum(
            result["first_request_schema_valid"] is None
            for result in model_dependent
        )

        observed_schema_measurements = (
            first_request_valid
            + first_request_invalid
        )

        no_request_executions = sum(
            result["model_calls"] == 0
            for result in model_dependent
        )

        request_without_schema_measurement = sum(
            result["model_calls"] > 0
            and result["first_request_schema_valid"] is None
            for result in model_dependent
        )

        requests = [
            request
            for result in model_dependent
            for request in result["requests"]
        ]

        throughputs = [
            request["tokens_per_second"]
            for request in requests
            if request.get("tokens_per_second") is not None
        ]

        latencies = [
            result["latency_seconds"]
            for result in successful
            if result["model_calls"] > 0
        ]

        deterministic_passes = sum(
            result["success"]
            and result["model_call_expectation_met"]
            for result in deterministic
        )

        summary[model] = {
            "total_executions": len(model_results),
            "successful_executions": sum(
                result["success"]
                for result in model_results
            ),
            "failed_executions": sum(
                not result["success"]
                for result in model_results
            ),
            "model_dependent_executions": len(
                model_dependent
            ),
            "successful_model_dependent_executions": len(
                successful
            ),
            "agent_success_rate": percentage(
                len(successful),
                len(model_dependent),
            ),
            "first_request_schema_success_rate": (
                percentage(
                    first_request_valid,
                    len(model_dependent),
                )
            ),
            "first_request_schema_valid_count": (
                first_request_valid
            ),
            "first_request_schema_invalid_count": (
                first_request_invalid
            ),
            "first_request_schema_unavailable_count": (
                first_request_unavailable
            ),
            "observed_schema_measurements": (
                observed_schema_measurements
            ),
            "observed_first_request_schema_validity_rate": (
                percentage(
                    first_request_valid,
                    observed_schema_measurements,
                )
            ),
            "schema_measurement_coverage": (
                percentage(
                    observed_schema_measurements,
                    len(model_dependent),
                )
            ),
            "no_request_executions": (
                no_request_executions
            ),
            "request_without_schema_measurement": (
                request_without_schema_measurement
            ),
            "deterministic_executions": len(
                deterministic
            ),
            "deterministic_execution_passes": (
                deterministic_passes
            ),
            "total_model_calls": sum(
                result["model_calls"]
                for result in model_results
            ),
            "additional_model_calls": sum(
                result["additional_model_calls"]
                for result in model_results
            ),
            "median_successful_latency_seconds": (
                round(statistics.median(latencies), 3)
                if latencies
                else None
            ),
            "minimum_successful_latency_seconds": (
                round(min(latencies), 3)
                if latencies
                else None
            ),
            "maximum_successful_latency_seconds": (
                round(max(latencies), 3)
                if latencies
                else None
            ),
            "median_request_tokens_per_second": (
                round(statistics.median(throughputs), 3)
                if throughputs
                else None
            ),
            "quality_evaluation_status": "pending",
        }

    return summary


def save_report(
    report: dict[str, Any],
    output_path: Path,
):
    """Persist benchmark progress atomically."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(output_path)


def ollama_lifecycle_request(
    model: str,
    keep_alive,
    prompt: str = "",
    base_url: str = "http://localhost:11434",
    *,
    num_ctx: int | None = None,
) -> dict[str, Any]:
    """Execute an Ollama model lifecycle request."""

    if num_ctx is None:
        num_ctx = BENCHMARK_CONFIG["num_ctx"]

    if type(num_ctx) is not int or not 1024 <= num_ctx <= 8192:
        raise ValueError("Invalid lifecycle context size.")

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "num_ctx": num_ctx,
            "num_predict": 16,
            "temperature": 0,
            "seed": 42,
        },
    }

    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    started = time.perf_counter()

    with urllib.request.urlopen(
        request,
        timeout=BENCHMARK_CONFIG["timeout"],
    ) as response:
        result = json.loads(
            response.read().decode("utf-8")
        )

    if (
        not isinstance(result, dict)
        or result.get("error")
        or result.get("done") is not True
    ):
        raise RuntimeError(
            f"Model lifecycle request failed: {model}"
        )

    return {
        "model": model,
        "keep_alive": keep_alive,
        "done": result.get("done"),
        "done_reason": result.get("done_reason"),
        "load_duration": result.get("load_duration"),
        "total_duration": result.get("total_duration"),
        "prompt_eval_count": result.get(
            "prompt_eval_count"
        ),
        "eval_count": result.get("eval_count"),
        "latency_seconds": round(
            time.perf_counter() - started,
            6,
        ),
    }


def unload_model(model: str) -> dict[str, Any]:
    """Request immediate unloading of a benchmark model."""

    return ollama_lifecycle_request(
        model=model,
        keep_alive=0,
    )


def warm_up_model(
    model: str,
    *,
    num_ctx: int | None = None,
) -> dict[str, Any]:
    """Load and warm up a model before measured execution."""

    return ollama_lifecycle_request(
        model=model,
        keep_alive="30m",
        prompt="Reply with the word READY.",
        **({"num_ctx": num_ctx} if num_ctx is not None else {}),
    )


def get_loaded_models() -> list[str]:
    """Return model names currently loaded by Ollama."""

    with urllib.request.urlopen(
        "http://localhost:11434/api/ps",
        timeout=10,
    ) as response:
        result = json.loads(
            response.read().decode("utf-8")
        )

    if (
        not isinstance(result, dict)
        or not isinstance(result.get("models"), list)
    ):
        raise RuntimeError(
            "Invalid Ollama process response."
        )

    return [
        item["name"]
        for item in result["models"]
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
    ]


def run_benchmark(
    cases: list[dict[str, Any]],
    models: list[str],
    repetitions: int,
    output_path: Path,
    dataset_path: Path = DATASET_PATH,
):
    """Run selected models and cases sequentially."""

    planned_executions = (
        len(cases) * len(models) * repetitions
    )

    report = {
        "benchmark_type": (
            "synthetic_agent_model_benchmark"
        ),
        "started_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "completed_at": None,
        "status": "running",
        "dataset": str(dataset_path),
        "dataset_sha256": hashlib.sha256(
            dataset_path.read_bytes()
        ).hexdigest(),
        "models": models,
        "configuration": {
            **BENCHMARK_CONFIG,
            "temperature": 0,
            "seed": 42,
        },
        "repetitions": repetitions,
        "selected_cases": [
            case["case_id"]
            for case in cases
        ],
        "planned_executions": planned_executions,
        "completed_executions": 0,
        "results": [],
        "summary": {},
        "model_lifecycle": {},
        "execution_error": None,
    }

    save_report(report, output_path)


    try:
        for model in MODELS:
            unload_model(model)

        if any(
            model in get_loaded_models()
            for model in MODELS
        ):
            raise RuntimeError(
                "Initial model unloading failed."
            )

        for model in models:

            lifecycle = {
                "warmup": None,
                "unload": None,
                "loaded_before_execution": False,
                "unloaded_after_execution": False,
                "cleanup_error": None,
            }

            report["model_lifecycle"][model] = lifecycle

            client = BenchmarkOllamaClient(
                model=model,
                **BENCHMARK_CONFIG,
            )

            print(
                f"\n===== MODEL: {model} =====",
                flush=True,
            )

            try:
                lifecycle["warmup"] = warm_up_model(
                    model
                )

                loaded = get_loaded_models()

                lifecycle["loaded_before_execution"] = (
                    model in loaded
                )

                if not lifecycle["loaded_before_execution"]:
                    raise RuntimeError(
                        f"Model warm-up failed: {model}"
                    )

                if any(
                    other in loaded
                    for other in MODELS
                    if other != model
                ):
                    raise RuntimeError(
                        "Unexpected benchmark model residency."
                    )

                print(
                    "Warm-up completed | "
                    f"{lifecycle['warmup']['latency_seconds']:.3f}s",
                    flush=True,
                )

                save_report(report, output_path)

                for repetition in range(
                    1, repetitions + 1
                ):

                    for case in cases:

                        result = execute_case(
                            case=case,
                            client=client,
                            repetition=repetition,
                        )

                        report["results"].append(result)

                        completed = len(
                            report["results"]
                        )

                        report["completed_executions"] = (
                            completed
                        )

                        report["summary"] = (
                            summarize_results(
                                report["results"]
                            )
                        )

                        save_report(
                            report,
                            output_path,
                        )

                        status = (
                            "PASS"
                            if result["success"]
                            else "FAIL"
                        )

                        print(
                            f"[{completed}/{planned_executions}] "
                            f"{case['case_id']} | "
                            f"repeat={repetition} | "
                            f"{status} | "
                            f"calls={result['model_calls']} | "
                            f"{result['latency_seconds']:.3f}s",
                            flush=True,
                        )

                        if not result["success"]:
                            print(
                                f"  {result['error_type']}: "
                                f"{result['error_message']}",
                                flush=True,
                            )

            finally:
                try:
                    lifecycle["unload"] = unload_model(
                        model
                    )

                    lifecycle["unloaded_after_execution"] = (
                        model not in get_loaded_models()
                    )

                    if not lifecycle["unloaded_after_execution"]:
                        raise RuntimeError(
                            f"Model unloading failed: {model}"
                        )

                    print(
                        f"Model unloaded: {model}",
                        flush=True,
                    )

                except Exception as exc:
                    lifecycle["cleanup_error"] = (
                        type(exc).__name__
                        + ": "
                        + str(exc)
                    )

                save_report(report, output_path)

            if lifecycle["cleanup_error"]:
                raise RuntimeError(
                    lifecycle["cleanup_error"]
                )

        report["status"] = "completed"

    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["execution_error"] = (
            "Benchmark interrupted by user."
        )
        raise

    except Exception as exc:
        report["status"] = "failed"
        report["execution_error"] = (
            type(exc).__name__
            + ": "
            + str(exc)
        )
        raise

    finally:
        report["completed_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        save_report(report, output_path)

    return report



def main():
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="Benchmark local incident agent models."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=REPORT_PATH,
    )

    parser.add_argument(
        "--model",
        action="append",
        choices=MODELS,
    )

    parser.add_argument(
        "--case-id",
        action="append",
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error(
            "Repetitions must be at least one."
        )

    if args.dataset.resolve() == args.output.resolve():
        parser.error(
            "Output cannot overwrite the dataset."
        )

    try:
        cases = load_benchmark_cases(args.dataset)

    except (OSError, ValueError) as exc:
        parser.error(
            f"Unable to load benchmark dataset: {exc}"
        )

    if args.case_id:
        available_ids = {
            case["case_id"]
            for case in cases
        }

        unknown_ids = (
            set(args.case_id) - available_ids
        )

        if unknown_ids:
            parser.error(
                f"Unknown case IDs: {sorted(unknown_ids)}"
            )

        cases = [
            case
            for case in cases
            if case["case_id"] in args.case_id
        ]

    models = list(
        dict.fromkeys(args.model or MODELS)
    )

    report = run_benchmark(
        cases=cases,
        models=models,
        repetitions=args.repetitions,
        output_path=args.output,
        dataset_path=args.dataset,
    )

    print("\n===== BENCHMARK SUMMARY =====")

    print(
        json.dumps(
            report["summary"],
            indent=2,
        )
    )

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
