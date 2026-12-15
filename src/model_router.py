"""Deterministic model registry and experimental routing policies."""

from dataclasses import dataclass, field
import time
import math
from enum import Enum
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class ModelCapability:
    """Recorded capabilities of a benchmarked generation model."""

    model: str
    digest_prefix: str
    expected_digest: str
    parameter_count_billions: float
    weight_quantization: str
    storage_mb: int
    supported_context: int
    reference_num_ctx: int
    reference_num_predict: int
    benchmark_successes: int
    benchmark_executions: int
    median_latency_seconds: float
    generation_tokens_per_second: float
    production_approved: bool = False

    @property
    def execution_success_rate(self) -> float:
        return (
            self.benchmark_successes
            / self.benchmark_executions
        )


DEFAULT_MODEL = "qwen2.5:3b"

MODEL_REGISTRY: Mapping[str, ModelCapability] = MappingProxyType({
    "qwen2.5:1.5b": ModelCapability(
        model="qwen2.5:1.5b",
        digest_prefix="65ec06548149",
        expected_digest="65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b",
        parameter_count_billions=1.5,
        weight_quantization="Q4_K_M",
        storage_mb=986,
        supported_context=32768,
        reference_num_ctx=8192,
        reference_num_predict=768,
        benchmark_successes=42,
        benchmark_executions=48,
        median_latency_seconds=3.268,
        generation_tokens_per_second=43.437,
    ),
    "qwen2.5:3b": ModelCapability(
        model="qwen2.5:3b",
        digest_prefix="357c53fb659c",
        expected_digest="357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b",
        parameter_count_billions=3.1,
        weight_quantization="Q4_K_M",
        storage_mb=1900,
        supported_context=32768,
        reference_num_ctx=8192,
        reference_num_predict=768,
        benchmark_successes=45,
        benchmark_executions=48,
        median_latency_seconds=6.063,
        generation_tokens_per_second=22.411,
    ),
})


def get_model_capability(model: str) -> ModelCapability:
    """Return a registered model without silently substituting another."""

    if not isinstance(model, str):
        raise TypeError("Model name must be a string.")

    if model not in MODEL_REGISTRY:
        raise ValueError("Model is not registered for routing.")

    return MODEL_REGISTRY[model]


def list_registered_models() -> tuple[str, ...]:
    """Return registered generation models in deterministic order."""

    return tuple(sorted(MODEL_REGISTRY))


class AgentType(str, Enum):
    """Supported multi-agent investigation roles."""

    EVIDENCE = "evidence"
    DIAGNOSIS = "diagnosis"
    REMEDIATION = "remediation"


class RoutingMode(str, Enum):
    """Supported routing execution modes."""

    STATIC = "static"
    EXPERIMENTAL = "experimental"


class RoutingStatus(str, Enum):
    """Possible outcomes of a routing decision."""

    SELECTED = "selected"
    REJECTED = "rejected"


class RoutingReason(str, Enum):
    """Deterministic and auditable routing reason codes."""

    STATIC_MODEL = "static_model"
    AGENT_PREFERENCE = "agent_preference"
    NO_ELIGIBLE_MODEL = "no_eligible_model"
    MODEL_UNAVAILABLE = "model_unavailable"
    CONTEXT_BUDGET_EXCEEDED = "context_budget_exceeded"
    MODEL_IDENTITY_MISMATCH = "model_identity_mismatch"
    RESOURCE_CONSTRAINT = "resource_constraint"


@dataclass(frozen=True)
class RoutingPolicy:
    """Trusted configuration for model selection."""

    mode: RoutingMode = RoutingMode.STATIC
    default_model: str = DEFAULT_MODEL

    def __post_init__(self) -> None:
        if not isinstance(self.mode, RoutingMode):
            raise TypeError("Invalid routing mode.")

        get_model_capability(self.default_model)


@dataclass(frozen=True)
class RoutingRequest:
    """Validated routing request for a known agent."""

    agent: AgentType

    def __post_init__(self) -> None:
        if not isinstance(self.agent, AgentType):
            raise TypeError("Invalid agent type.")


@dataclass(frozen=True)
class RoutingDecision:
    """Immutable and auditable model selection outcome."""

    agent: AgentType
    mode: RoutingMode
    status: RoutingStatus
    selected_model: str | None
    reason: RoutingReason
    resource_failure: "ResourceFailureReason | None" = None

    def __post_init__(self) -> None:
        if not isinstance(self.agent, AgentType):
            raise TypeError("Invalid agent type.")

        if not isinstance(self.mode, RoutingMode):
            raise TypeError("Invalid routing mode.")

        if not isinstance(self.status, RoutingStatus):
            raise TypeError("Invalid routing status.")

        if not isinstance(self.reason, RoutingReason):
            raise TypeError("Invalid routing reason.")

        if self.resource_failure is not None:

            if not isinstance(
                self.resource_failure,
                ResourceFailureReason,
            ):
                raise TypeError(
                    "Invalid resource failure classification."
                )

            if self.status is not RoutingStatus.REJECTED:
                raise ValueError(
                    "Selected decision cannot contain a resource failure."
                )

            expected_reason = (
                RoutingReason.MODEL_IDENTITY_MISMATCH
                if self.resource_failure
                is ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH
                else RoutingReason.RESOURCE_CONSTRAINT
            )

            if self.reason is not expected_reason:
                raise ValueError(
                    "Resource failure does not match routing reason."
                )

        selection_reasons = {
            RoutingReason.STATIC_MODEL,
            RoutingReason.AGENT_PREFERENCE,
        }

        if self.status is RoutingStatus.SELECTED:
            if self.selected_model is None:
                raise ValueError(
                    "Selected decision requires a model."
                )

            get_model_capability(self.selected_model)

            if self.reason not in selection_reasons:
                raise ValueError(
                    "Invalid reason for selected decision."
                )

            if (
                self.mode is RoutingMode.STATIC
                and self.reason is not RoutingReason.STATIC_MODEL
            ):
                raise ValueError(
                    "Static mode requires static selection."
                )

            if (
                self.mode is RoutingMode.EXPERIMENTAL
                and self.reason is not RoutingReason.AGENT_PREFERENCE
            ):
                raise ValueError(
                    "Experimental mode requires agent preference."
                )

        else:
            if self.selected_model is not None:
                raise ValueError(
                    "Rejected decision cannot select a model."
                )

            if self.reason in selection_reasons:
                raise ValueError(
                    "Invalid reason for rejected decision."
                )

    @property
    def production_approved(self) -> bool:
        """New routing decisions are not production-approved."""

        return False

    def to_dict(self) -> dict:
        """Return a JSON-compatible decision record."""

        return {
            "agent": self.agent.value,
            "mode": self.mode.value,
            "status": self.status.value,
            "selected_model": self.selected_model,
            "reason": self.reason.value,
            "production_approved": self.production_approved,
        }


AGENT_MODEL_PREFERENCES: Mapping[AgentType, str] = MappingProxyType({
    AgentType.EVIDENCE: "qwen2.5:3b",
    AgentType.DIAGNOSIS: "qwen2.5:1.5b",
    AgentType.REMEDIATION: "qwen2.5:3b",
})


@dataclass(frozen=True)
class ModelRouter:
    """Deterministic model selection using trusted routing policies."""

    policy: RoutingPolicy = RoutingPolicy()

    def __post_init__(self) -> None:
        if not isinstance(self.policy, RoutingPolicy):
            raise TypeError("Invalid routing policy.")

    def select(
        self,
        request: RoutingRequest,
    ) -> RoutingDecision:
        """Select a provisional model without executing inference."""

        if not isinstance(request, RoutingRequest):
            raise TypeError("Invalid routing request.")

        if self.policy.mode is RoutingMode.STATIC:
            return RoutingDecision(
                agent=request.agent,
                mode=self.policy.mode,
                status=RoutingStatus.SELECTED,
                selected_model=self.policy.default_model,
                reason=RoutingReason.STATIC_MODEL,
            )

        preferred_model = AGENT_MODEL_PREFERENCES.get(
            request.agent
        )

        if preferred_model is None:
            return RoutingDecision(
                agent=request.agent,
                mode=self.policy.mode,
                status=RoutingStatus.REJECTED,
                selected_model=None,
                reason=RoutingReason.NO_ELIGIBLE_MODEL,
            )

        return RoutingDecision(
            agent=request.agent,
            mode=self.policy.mode,
            status=RoutingStatus.SELECTED,
            selected_model=preferred_model,
            reason=RoutingReason.AGENT_PREFERENCE,
        )

    def select_for_prompt(
        self,
        request: RoutingRequest,
        prompt: str,
        *,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> RoutingDecision:
        """Select a model and enforce its context eligibility."""

        from src.llm_client import (
            OllamaClient,
            LLMContextBudgetError,
        )

        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string.")

        decision = self.select(request)

        if decision.status is RoutingStatus.REJECTED:
            return decision

        capability = get_model_capability(
            decision.selected_model
        )

        context = (
            capability.reference_num_ctx
            if num_ctx is None
            else num_ctx
        )

        output = (
            capability.reference_num_predict
            if num_predict is None
            else num_predict
        )

        if type(context) is not int:
            raise TypeError("Context must be an integer.")

        if type(output) is not int:
            raise TypeError("Output budget must be an integer.")

        if context > capability.supported_context:
            raise ValueError(
                "Context exceeds registered model capability."
            )

        client = OllamaClient(
            model=capability.model,
            num_ctx=context,
            num_predict=output,
        )

        try:
            client.validate_context_budget(prompt)

        except LLMContextBudgetError:
            return RoutingDecision(
                agent=request.agent,
                mode=self.policy.mode,
                status=RoutingStatus.REJECTED,
                selected_model=None,
                reason=RoutingReason.CONTEXT_BUDGET_EXCEEDED,
            )

        return decision


    def select_eligible(
        self,
        request: RoutingRequest,
        prompt: str,
        snapshot: "RuntimeSnapshot",
        *,
        resource_policy: "ResourcePolicy | None" = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> RoutingDecision:
        """Select a candidate satisfying all eligibility checks."""

        if not isinstance(snapshot, RuntimeSnapshot):
            raise TypeError("Invalid runtime snapshot.")

        if resource_policy is None:
            resource_policy = ResourcePolicy()

        if not isinstance(resource_policy, ResourcePolicy):
            raise TypeError("Invalid resource policy.")

        decision = self.select_for_prompt(
            request,
            prompt,
            num_ctx=num_ctx,
            num_predict=num_predict,
        )

        if decision.status is RoutingStatus.REJECTED:
            return decision

        model = decision.selected_model

        reason = verify_model_identity(
            model,
            snapshot,
        )

        resource_failure = None

        if reason is None:
            resource_failure = classify_resource_failure(
                model,
                snapshot,
                resource_policy,
            )

            if resource_failure is not None:
                reason = (
                    RoutingReason.MODEL_IDENTITY_MISMATCH
                    if resource_failure
                    is ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH
                    else RoutingReason.RESOURCE_CONSTRAINT
                )

        if reason is not None:
            return RoutingDecision(
                agent=request.agent,
                mode=self.policy.mode,
                status=RoutingStatus.REJECTED,
                selected_model=None,
                reason=reason,
                resource_failure=resource_failure,
            )

        return decision

def _validate_runtime_name(name: str) -> None:
    """Validate a runtime model identifier."""

    if not isinstance(name, str):
        raise TypeError("Model name must be a string.")

    if not name or name != name.strip():
        raise ValueError("Invalid runtime model name.")


def _validate_runtime_digest(digest: str) -> None:
    """Validate a complete hexadecimal model digest."""

    if not isinstance(digest, str):
        raise TypeError("Model digest must be a string.")

    if len(digest) != 64 or any(
        char not in "0123456789abcdef"
        for char in digest
    ):
        raise ValueError("Invalid model digest.")


def _validate_runtime_integer(
    value: int,
    field: str,
    minimum: int = 0,
) -> None:
    """Validate integer runtime measurements."""

    if type(value) is not int:
        raise TypeError(f"{field} must be an integer.")

    if value < minimum:
        raise ValueError(f"Invalid {field}.")


@dataclass(frozen=True)
class InstalledModel:
    """Validated metadata for an installed Ollama model."""

    model: str
    digest: str
    size_bytes: int
    quantization: str
    supported_context: int

    def __post_init__(self) -> None:
        _validate_runtime_name(self.model)
        _validate_runtime_digest(self.digest)

        _validate_runtime_integer(
            self.size_bytes,
            "model size",
            minimum=1,
        )

        _validate_runtime_integer(
            self.supported_context,
            "supported context",
            minimum=1,
        )

        if not isinstance(self.quantization, str):
            raise TypeError("Quantization must be a string.")

        if not self.quantization.strip():
            raise ValueError("Quantization cannot be empty.")


@dataclass(frozen=True)
class LoadedModel:
    """Validated metadata for a resident Ollama model."""

    model: str
    digest: str
    size_bytes: int
    size_vram_bytes: int
    context_length: int

    def __post_init__(self) -> None:
        _validate_runtime_name(self.model)
        _validate_runtime_digest(self.digest)

        _validate_runtime_integer(
            self.size_bytes,
            "loaded model size",
            minimum=1,
        )

        _validate_runtime_integer(
            self.size_vram_bytes,
            "VRAM size",
        )

        _validate_runtime_integer(
            self.context_length,
            "loaded context",
            minimum=1,
        )


@dataclass(frozen=True)
class RuntimeSnapshot:
    """Immutable observation of model and system resources."""

    installed_models: tuple[InstalledModel, ...]
    loaded_models: tuple[LoadedModel, ...]
    total_memory_bytes: int
    memory_free_percent: int | None = None
    captured_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if type(self.captured_at) not in (int, float):
            raise TypeError("Invalid snapshot timestamp.")

        if (
            not math.isfinite(self.captured_at)
            or self.captured_at < 0
        ):
            raise ValueError("Invalid snapshot timestamp.")

        if not isinstance(self.installed_models, tuple):
            raise TypeError("Installed models must be a tuple.")

        if not isinstance(self.loaded_models, tuple):
            raise TypeError("Loaded models must be a tuple.")

        if not all(
            isinstance(model, InstalledModel)
            for model in self.installed_models
        ):
            raise TypeError("Invalid installed model record.")

        if not all(
            isinstance(model, LoadedModel)
            for model in self.loaded_models
        ):
            raise TypeError("Invalid loaded model record.")

        _validate_runtime_integer(
            self.total_memory_bytes,
            "total memory",
            minimum=1,
        )

        if self.memory_free_percent is not None:
            _validate_runtime_integer(
                self.memory_free_percent,
                "memory free percentage",
            )

            if self.memory_free_percent > 100:
                raise ValueError(
                    "Memory free percentage cannot exceed 100."
                )

        installed_names = [
            model.model
            for model in self.installed_models
        ]

        loaded_names = [
            model.model
            for model in self.loaded_models
        ]

        if len(installed_names) != len(set(installed_names)):
            raise ValueError("Duplicate installed model names.")

        if len(loaded_names) != len(set(loaded_names)):
            raise ValueError("Duplicate loaded model names.")

    def get_installed(
        self,
        model: str,
    ) -> InstalledModel | None:
        """Find an installed model by exact name."""

        _validate_runtime_name(model)

        return next(
            (
                item
                for item in self.installed_models
                if item.model == model
            ),
            None,
        )

    def get_loaded(
        self,
        model: str,
    ) -> LoadedModel | None:
        """Find a resident model by exact name."""

        _validate_runtime_name(model)

        return next(
            (
                item
                for item in self.loaded_models
                if item.model == model
            ),
            None,
        )


class RuntimeDiscoveryError(RuntimeError):
    """Runtime metadata could not be retrieved or validated."""


@dataclass(frozen=True)
class OllamaRuntimeDiscovery:
    """Read local Ollama metadata without loading models."""

    timeout: int = 5

    def __post_init__(self) -> None:
        _validate_runtime_integer(
            self.timeout,
            "discovery timeout",
            minimum=1,
        )

    def _fetch(self, endpoint: str) -> dict:
        """Retrieve metadata from an allowed local endpoint."""

        import json
        import urllib.request
        import urllib.error

        if endpoint not in ("/api/tags", "/api/ps"):
            raise ValueError("Unsupported discovery endpoint.")

        url = "http://localhost:11434" + endpoint

        try:
            request = urllib.request.Request(
                url,
                method="GET",
            )

            class RejectRedirects(
                urllib.request.HTTPRedirectHandler
            ):
                def redirect_request(
                    self,
                    req,
                    fp,
                    code,
                    msg,
                    headers,
                    newurl,
                ):
                    raise RuntimeDiscoveryError(
                        "Runtime discovery redirects are prohibited."
                    )

            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}),
                RejectRedirects(),
            )

            with opener.open(
                request,
                timeout=self.timeout,
            ) as response:
                raw = response.read(2_000_001)

            if len(raw) > 2_000_000:
                raise RuntimeDiscoveryError(
                    "Runtime metadata response is too large."
                )

            def reject_duplicate_keys(pairs):
                result = {}

                for key, value in pairs:
                    if key in result:
                        raise ValueError(
                            "Duplicate runtime metadata key."
                        )

                    result[key] = value

                return result

            def reject_constant(value):
                raise ValueError(
                    "Invalid runtime JSON constant."
                )

            data = json.loads(
                raw,
                object_pairs_hook=reject_duplicate_keys,
                parse_constant=reject_constant,
            )

        except (
            urllib.error.URLError,
            OSError,
            ValueError,
        ) as exc:
            raise RuntimeDiscoveryError(
                "Could not retrieve Ollama runtime metadata."
            ) from exc

        if not isinstance(data, dict):
            raise RuntimeDiscoveryError(
                "Invalid runtime metadata response."
            )

        if not isinstance(data.get("models"), list):
            raise RuntimeDiscoveryError(
                "Runtime response requires a model list."
            )

        return data

    @staticmethod
    def _model_name(record: dict) -> str:
        """Require consistent model identifiers."""

        if not isinstance(record, dict):
            raise TypeError("Invalid runtime model record.")

        name = record["name"]
        model = record["model"]

        _validate_runtime_name(name)
        _validate_runtime_name(model)

        if name != model:
            raise ValueError(
                "Conflicting runtime model identifiers."
            )

        return model

    @classmethod
    def _parse_installed(
        cls,
        record: dict,
    ) -> InstalledModel:
        """Convert installed metadata into a validated record."""

        model = cls._model_name(record)
        details = record["details"]

        if not isinstance(details, dict):
            raise TypeError("Invalid model details.")

        return InstalledModel(
            model=model,
            digest=record["digest"],
            size_bytes=record["size"],
            quantization=details["quantization_level"],
            supported_context=details["context_length"],
        )

    @classmethod
    def _parse_loaded(
        cls,
        record: dict,
    ) -> LoadedModel:
        """Convert resident metadata into a validated record."""

        return LoadedModel(
            model=cls._model_name(record),
            digest=record["digest"],
            size_bytes=record["size"],
            size_vram_bytes=record["size_vram"],
            context_length=record["context_length"],
        )

    def discover(
        self,
        *,
        total_memory_bytes: int,
        memory_free_percent: int | None = None,
    ) -> RuntimeSnapshot:
        """Discover installed and loaded model metadata."""

        # Validate supplied system measurements before I/O.
        RuntimeSnapshot(
            installed_models=(),
            loaded_models=(),
            total_memory_bytes=total_memory_bytes,
            memory_free_percent=memory_free_percent,
        )

        captured_at = time.monotonic()

        installed_data = self._fetch("/api/tags")
        loaded_data = self._fetch("/api/ps")

        try:
            installed = tuple(
                self._parse_installed(record)
                for record in installed_data["models"]
            )

            loaded = tuple(
                self._parse_loaded(record)
                for record in loaded_data["models"]
            )

            return RuntimeSnapshot(
                installed_models=installed,
                loaded_models=loaded,
                total_memory_bytes=total_memory_bytes,
                memory_free_percent=memory_free_percent,
                captured_at=captured_at,
            )

        except (
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            raise RuntimeDiscoveryError(
                "Invalid Ollama runtime model metadata."
            ) from exc


def verify_model_identity(
    model: str,
    snapshot: RuntimeSnapshot,
) -> RoutingReason | None:
    """Return a rejection reason or None when identity matches."""

    capability = get_model_capability(model)

    if not isinstance(snapshot, RuntimeSnapshot):
        raise TypeError("Invalid runtime snapshot.")

    installed = snapshot.get_installed(model)

    if installed is None:
        return RoutingReason.MODEL_UNAVAILABLE

    if (
        installed.digest != capability.expected_digest
        or installed.quantization
        != capability.weight_quantization
        or installed.supported_context
        != capability.supported_context
    ):
        return RoutingReason.MODEL_IDENTITY_MISMATCH

    loaded = snapshot.get_loaded(model)

    if loaded is not None:
        if (
            loaded.digest != capability.expected_digest
            or loaded.context_length
            > capability.supported_context
        ):
            return RoutingReason.MODEL_IDENTITY_MISMATCH

    return None


ALLOWED_EMBEDDING_MODEL = "nomic-embed-text:latest"

EXPECTED_EMBEDDING_DIGEST = (
    "0a109f422b47e3a30ba2b10eca18548e9"
    "44e8a23073ee3f3e947efcf3c45e59f"
)


@dataclass(frozen=True)
class ResourcePolicy:
    """Conservative experimental resource admission policy."""

    minimum_total_memory_bytes: int = 8 * 1024**3
    minimum_memory_free_percent: int = 25
    maximum_snapshot_age_seconds: int = 5

    def __post_init__(self) -> None:
        _validate_runtime_integer(
            self.minimum_total_memory_bytes,
            "minimum physical memory",
            minimum=1,
        )

        _validate_runtime_integer(
            self.minimum_memory_free_percent,
            "minimum memory free percentage",
            minimum=1,
        )

        _validate_runtime_integer(
            self.maximum_snapshot_age_seconds,
            "maximum snapshot age",
            minimum=1,
        )

        if self.minimum_memory_free_percent > 100:
            raise ValueError(
                "Minimum memory percentage cannot exceed 100."
            )


class ResourceFailureReason(str, Enum):
    """Detailed resource admission failure classifications."""

    STALE_SNAPSHOT = "stale_snapshot"
    FUTURE_SNAPSHOT = "future_snapshot"
    INSUFFICIENT_TOTAL_MEMORY = "insufficient_total_memory"
    MEMORY_INFORMATION_UNAVAILABLE = "memory_information_unavailable"
    INSUFFICIENT_FREE_MEMORY = "insufficient_free_memory"
    EMBEDDING_IDENTITY_MISMATCH = "embedding_identity_mismatch"
    UNKNOWN_RESIDENT_MODEL = "unknown_resident_model"
    RESIDENT_MODEL_IDENTITY_MISMATCH = "resident_model_identity_mismatch"
    INCOMPATIBLE_RESIDENT_MODEL = "incompatible_resident_model"


def classify_resource_failure(
    model: str,
    snapshot: RuntimeSnapshot,
    policy: ResourcePolicy = ResourcePolicy(),
) -> ResourceFailureReason | None:
    """Classify resource failures without executing inference."""

    get_model_capability(model)

    if not isinstance(snapshot, RuntimeSnapshot):
        raise TypeError("Invalid runtime snapshot.")

    if not isinstance(policy, ResourcePolicy):
        raise TypeError("Invalid resource policy.")

    age = time.monotonic() - snapshot.captured_at

    if age < 0:
        return ResourceFailureReason.FUTURE_SNAPSHOT

    if age > policy.maximum_snapshot_age_seconds:
        return ResourceFailureReason.STALE_SNAPSHOT

    if (
        snapshot.total_memory_bytes
        < policy.minimum_total_memory_bytes
    ):
        return ResourceFailureReason.INSUFFICIENT_TOTAL_MEMORY

    if snapshot.memory_free_percent is None:
        return ResourceFailureReason.MEMORY_INFORMATION_UNAVAILABLE

    if (
        snapshot.memory_free_percent
        < policy.minimum_memory_free_percent
    ):
        return ResourceFailureReason.INSUFFICIENT_FREE_MEMORY

    incompatible_resident = False

    for loaded in snapshot.loaded_models:

        if loaded.model == model:
            continue

        if loaded.model == ALLOWED_EMBEDDING_MODEL:

            installed = snapshot.get_installed(
                ALLOWED_EMBEDDING_MODEL
            )

            if (
                installed is None
                or installed.digest != EXPECTED_EMBEDDING_DIGEST
                or loaded.digest != EXPECTED_EMBEDDING_DIGEST
            ):
                return ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH

            continue

        if loaded.model not in list_registered_models():
            return ResourceFailureReason.UNKNOWN_RESIDENT_MODEL

        if verify_model_identity(
            loaded.model,
            snapshot,
        ) is not None:
            return ResourceFailureReason.RESIDENT_MODEL_IDENTITY_MISMATCH

        incompatible_resident = True

    if incompatible_resident:
        return ResourceFailureReason.INCOMPATIBLE_RESIDENT_MODEL

    return None


def verify_resource_eligibility(
    model: str,
    snapshot: RuntimeSnapshot,
    policy: ResourcePolicy = ResourcePolicy(),
) -> RoutingReason | None:
    """Preserve the existing resource admission interface."""

    failure = classify_resource_failure(
        model,
        snapshot,
        policy,
    )

    if failure is None:
        return None

    if failure is ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH:
        return RoutingReason.MODEL_IDENTITY_MISMATCH

    return RoutingReason.RESOURCE_CONSTRAINT

@dataclass(frozen=True)
class MacOSRuntimeSnapshotProvider:
    """Collect fresh local resource and Ollama runtime metadata."""

    discovery: OllamaRuntimeDiscovery = field(
        default_factory=OllamaRuntimeDiscovery,
    )

    def __post_init__(self):
        if not isinstance(
            self.discovery,
            OllamaRuntimeDiscovery,
        ):
            raise TypeError("Invalid runtime discovery provider.")

    def __call__(self) -> RuntimeSnapshot:
        import platform
        import re
        import subprocess

        if platform.system() != "Darwin":
            raise RuntimeDiscoveryError(
                "macOS runtime provider requires Darwin."
            )

        captured_at = time.monotonic()

        try:
            total_memory = int(
                subprocess.check_output(
                    ["/usr/sbin/sysctl", "-n", "hw.memsize"],
                    text=True,
                    timeout=5,
                ).strip()
            )

            pressure = subprocess.check_output(
                ["/usr/bin/memory_pressure", "-Q"],
                text=True,
                timeout=5,
            )

            matches = re.findall(
                r"System-wide memory free percentage:\s*(\d+)%",
                pressure,
            )

            if len(matches) != 1:
                raise ValueError(
                    "Invalid memory pressure measurement."
                )

            memory_percent = int(matches[0])

            if total_memory <= 0:
                raise ValueError("Invalid total memory.")

            if not 0 <= memory_percent <= 100:
                raise ValueError("Invalid memory percentage.")

        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
        ) as exc:
            raise RuntimeDiscoveryError(
                "Could not collect system resource metadata."
            ) from exc

        snapshot = self.discovery.discover(
            total_memory_bytes=total_memory,
            memory_free_percent=memory_percent,
        )

        from dataclasses import replace

        return replace(
            snapshot,
            captured_at=captured_at,
        )

class RecoveryStatus(str, Enum):
    """Outcome of failure recovery classification."""

    CANDIDATE_ALLOWED = "candidate_allowed"
    BLOCKED = "blocked"


class RecoveryReason(str, Enum):
    """Deterministic recovery classification reasons."""

    INCOMPATIBLE_RESIDENT_MODEL = "incompatible_resident_model"
    NON_RECOVERABLE_FAILURE = "non_recoverable_failure"
    UNCLASSIFIED_FAILURE = "unclassified_failure"


@dataclass(frozen=True)
class RecoveryDecision:
    """Immutable recovery classification, not inference authorization."""

    status: RecoveryStatus
    reason: RecoveryReason

    def __post_init__(self) -> None:
        if not isinstance(self.status, RecoveryStatus):
            raise TypeError("Invalid recovery status.")

        if not isinstance(self.reason, RecoveryReason):
            raise TypeError("Invalid recovery reason.")

        if self.status is RecoveryStatus.CANDIDATE_ALLOWED:
            if self.reason is not RecoveryReason.INCOMPATIBLE_RESIDENT_MODEL:
                raise ValueError("Invalid recovery candidate reason.")

        elif self.reason is RecoveryReason.INCOMPATIBLE_RESIDENT_MODEL:
            raise ValueError("Invalid blocked recovery reason.")

    @property
    def candidate_allowed(self) -> bool:
        return self.status is RecoveryStatus.CANDIDATE_ALLOWED

    @property
    def production_approved(self) -> bool:
        return False

    def to_dict(self) -> dict:
        return {
            "status": self.status.value,
            "reason": self.reason.value,
            "candidate_allowed": self.candidate_allowed,
            "production_approved": self.production_approved,
        }


def classify_recovery_failure(
    error: Exception,
) -> RecoveryDecision:
    """Classify a failure without selecting or executing another model."""

    from src.llm_client import LLMAdmissionError

    if not isinstance(error, Exception):
        raise TypeError("Invalid recovery failure.")

    if type(error) is not LLMAdmissionError:
        return RecoveryDecision(
            status=RecoveryStatus.BLOCKED,
            reason=RecoveryReason.NON_RECOVERABLE_FAILURE,
        )

    if (
        error.reason == RoutingReason.RESOURCE_CONSTRAINT.value
        and error.resource_failure
        == ResourceFailureReason.INCOMPATIBLE_RESIDENT_MODEL.value
    ):
        return RecoveryDecision(
            status=RecoveryStatus.CANDIDATE_ALLOWED,
            reason=RecoveryReason.INCOMPATIBLE_RESIDENT_MODEL,
        )

    if error.reason is None:
        return RecoveryDecision(
            status=RecoveryStatus.BLOCKED,
            reason=RecoveryReason.UNCLASSIFIED_FAILURE,
        )

    return RecoveryDecision(
        status=RecoveryStatus.BLOCKED,
        reason=RecoveryReason.NON_RECOVERABLE_FAILURE,
    )

# ============================================================
# Experimental fallback policy and candidate registry
# ============================================================

FALLBACK_MODEL_CANDIDATES: Mapping[
    tuple[AgentType, str], str
] = MappingProxyType({
    (
        AgentType.DIAGNOSIS,
        "qwen2.5:1.5b",
    ): "qwen2.5:3b",
})


@dataclass(frozen=True)
class FallbackPolicy:
    """Explicit opt-in configuration for bounded model fallback."""

    enabled: bool = False
    max_fallback_attempts: int = 1

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("Fallback enabled must be a boolean.")

        if type(self.max_fallback_attempts) is not int:
            raise TypeError("Fallback attempt limit must be an integer.")

        if self.max_fallback_attempts != 1:
            raise ValueError(
                "Experimental fallback permits exactly one transition."
            )

    @property
    def production_approved(self) -> bool:
        return False


def get_fallback_candidate(
    agent: AgentType,
    primary_model: str,
    mode: RoutingMode,
    policy: FallbackPolicy,
) -> str | None:
    """Return a registered alternative without authorizing inference."""

    if not isinstance(agent, AgentType):
        raise TypeError("Invalid fallback agent.")

    if not isinstance(mode, RoutingMode):
        raise TypeError("Invalid fallback routing mode.")

    if not isinstance(policy, FallbackPolicy):
        raise TypeError("Invalid fallback policy.")

    get_model_capability(primary_model)

    if not policy.enabled:
        return None

    if mode is not RoutingMode.EXPERIMENTAL:
        return None

    candidate = FALLBACK_MODEL_CANDIDATES.get(
        (agent, primary_model)
    )

    if candidate is None:
        return None

    get_model_capability(candidate)

    if candidate == primary_model:
        raise ValueError("Circular fallback candidate.")

    return candidate

# ============================================================
# Recovery classification and fallback planning
# ============================================================

class FallbackPlanStatus(str, Enum):
    CANDIDATE_SELECTED = "candidate_selected"
    BLOCKED = "blocked"


class FallbackPlanReason(str, Enum):
    FALLBACK_DISABLED = "fallback_disabled"
    RECOVERY_NOT_ALLOWED = "recovery_not_allowed"
    NO_REGISTERED_CANDIDATE = "no_registered_candidate"
    ATTEMPT_LIMIT_REACHED = "attempt_limit_reached"
    CANDIDATE_SELECTED = "candidate_selected"


@dataclass(frozen=True)
class FallbackPlan:
    """A proposed alternative, not runtime admission authorization."""

    agent: AgentType
    primary_model: str
    candidate_model: str | None
    status: FallbackPlanStatus
    reason: FallbackPlanReason

    def __post_init__(self) -> None:
        if not isinstance(self.agent, AgentType):
            raise TypeError("Invalid fallback plan agent.")

        get_model_capability(self.primary_model)

        if not isinstance(self.status, FallbackPlanStatus):
            raise TypeError("Invalid fallback plan status.")

        if not isinstance(self.reason, FallbackPlanReason):
            raise TypeError("Invalid fallback plan reason.")

        if self.status is FallbackPlanStatus.CANDIDATE_SELECTED:
            if self.reason is not FallbackPlanReason.CANDIDATE_SELECTED:
                raise ValueError("Invalid selected fallback reason.")

            if self.candidate_model is None:
                raise ValueError("Selected fallback requires a candidate.")

            get_model_capability(self.candidate_model)

            if self.candidate_model == self.primary_model:
                raise ValueError("Circular fallback plan.")

            registered = FALLBACK_MODEL_CANDIDATES.get(
                (self.agent, self.primary_model)
            )

            if registered != self.candidate_model:
                raise ValueError("Unregistered fallback candidate.")

        else:
            if self.candidate_model is not None:
                raise ValueError("Blocked fallback cannot select a model.")

            if self.reason is FallbackPlanReason.CANDIDATE_SELECTED:
                raise ValueError("Invalid blocked fallback reason.")

    @property
    def candidate_selected(self) -> bool:
        return self.status is FallbackPlanStatus.CANDIDATE_SELECTED

    @property
    def production_approved(self) -> bool:
        return False

    def to_dict(self) -> dict:
        return {
            "agent": self.agent.value,
            "primary_model": self.primary_model,
            "candidate_model": self.candidate_model,
            "status": self.status.value,
            "reason": self.reason.value,
            "production_approved": self.production_approved,
        }


def plan_model_fallback(
    request: RoutingRequest,
    primary_model: str,
    mode: RoutingMode,
    policy: FallbackPolicy,
    error: Exception,
    *,
    attempts_used: int = 0,
) -> FallbackPlan:
    """Combine recovery classification and trusted fallback policy."""

    if not isinstance(request, RoutingRequest):
        raise TypeError("Invalid fallback request.")

    if not isinstance(mode, RoutingMode):
        raise TypeError("Invalid fallback routing mode.")

    if not isinstance(policy, FallbackPolicy):
        raise TypeError("Invalid fallback policy.")

    if not isinstance(error, Exception):
        raise TypeError("Invalid fallback failure.")

    get_model_capability(primary_model)

    if type(attempts_used) is not int:
        raise TypeError("Fallback attempt count must be an integer.")

    if attempts_used < 0:
        raise ValueError("Fallback attempt count cannot be negative.")

    def blocked(reason: FallbackPlanReason) -> FallbackPlan:
        return FallbackPlan(
            agent=request.agent,
            primary_model=primary_model,
            candidate_model=None,
            status=FallbackPlanStatus.BLOCKED,
            reason=reason,
        )

    if not policy.enabled:
        return blocked(FallbackPlanReason.FALLBACK_DISABLED)

    if attempts_used >= policy.max_fallback_attempts:
        return blocked(FallbackPlanReason.ATTEMPT_LIMIT_REACHED)

    recovery = classify_recovery_failure(error)

    if not recovery.candidate_allowed:
        return blocked(FallbackPlanReason.RECOVERY_NOT_ALLOWED)

    candidate = get_fallback_candidate(
        request.agent,
        primary_model,
        mode,
        policy,
    )

    if candidate is None:
        return blocked(FallbackPlanReason.NO_REGISTERED_CANDIDATE)

    return FallbackPlan(
        agent=request.agent,
        primary_model=primary_model,
        candidate_model=candidate,
        status=FallbackPlanStatus.CANDIDATE_SELECTED,
        reason=FallbackPlanReason.CANDIDATE_SELECTED,
    )

# ============================================================
# Fallback runtime eligibility
# ============================================================

class FallbackEligibilityReason(str, Enum):
    ELIGIBLE = "eligible"
    PLAN_BLOCKED = "plan_blocked"
    POLICY_REJECTED = "policy_rejected"
    MODEL_UNAVAILABLE = "model_unavailable"
    MODEL_IDENTITY_MISMATCH = "model_identity_mismatch"
    RESOURCE_CONSTRAINT = "resource_constraint"
    CANDIDATE_NOT_RESIDENT = "candidate_not_resident"


@dataclass(frozen=True)
class FallbackEligibilityDecision:
    """Runtime eligibility evidence, not inference authorization."""

    reason: FallbackEligibilityReason
    resource_failure: ResourceFailureReason | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.reason, FallbackEligibilityReason):
            raise TypeError("Invalid fallback eligibility reason.")

        if self.resource_failure is not None:
            if not isinstance(
                self.resource_failure, ResourceFailureReason
            ):
                raise TypeError("Invalid resource failure classification.")

            expected = (
                FallbackEligibilityReason.MODEL_IDENTITY_MISMATCH
                if self.resource_failure
                is ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH
                else FallbackEligibilityReason.RESOURCE_CONSTRAINT
            )

            if self.reason is not expected:
                raise ValueError("Inconsistent eligibility classification.")

        elif self.reason is FallbackEligibilityReason.RESOURCE_CONSTRAINT:
            raise ValueError("Resource rejection requires classification.")

    @property
    def eligible(self) -> bool:
        return self.reason is FallbackEligibilityReason.ELIGIBLE

    @property
    def production_approved(self) -> bool:
        return False

    def to_dict(self) -> dict:
        return {
            "eligible": self.eligible,
            "reason": self.reason.value,
            "resource_failure": (
                self.resource_failure.value
                if self.resource_failure is not None
                else None
            ),
            "production_approved": self.production_approved,
        }


def evaluate_fallback_eligibility(
    plan: FallbackPlan,
    mode: RoutingMode,
    policy: FallbackPolicy,
    snapshot: RuntimeSnapshot,
) -> FallbackEligibilityDecision:
    """Evaluate an already-resident alternative using runtime evidence."""

    if not isinstance(plan, FallbackPlan):
        raise TypeError("Invalid fallback plan.")

    if not isinstance(mode, RoutingMode):
        raise TypeError("Invalid fallback routing mode.")

    if not isinstance(policy, FallbackPolicy):
        raise TypeError("Invalid fallback policy.")

    if not isinstance(snapshot, RuntimeSnapshot):
        raise TypeError("Invalid runtime snapshot.")

    if not plan.candidate_selected:
        return FallbackEligibilityDecision(
            FallbackEligibilityReason.PLAN_BLOCKED
        )

    candidate = get_fallback_candidate(
        plan.agent,
        plan.primary_model,
        mode,
        policy,
    )

    if candidate is None or candidate != plan.candidate_model:
        return FallbackEligibilityDecision(
            FallbackEligibilityReason.POLICY_REJECTED
        )

    identity_failure = verify_model_identity(
        candidate,
        snapshot,
    )

    if identity_failure is RoutingReason.MODEL_UNAVAILABLE:
        return FallbackEligibilityDecision(
            FallbackEligibilityReason.MODEL_UNAVAILABLE
        )

    if identity_failure is not None:
        return FallbackEligibilityDecision(
            FallbackEligibilityReason.MODEL_IDENTITY_MISMATCH
        )

    resource_failure = classify_resource_failure(
        candidate,
        snapshot,
    )

    if resource_failure is not None:
        reason = (
            FallbackEligibilityReason.MODEL_IDENTITY_MISMATCH
            if resource_failure
            is ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH
            else FallbackEligibilityReason.RESOURCE_CONSTRAINT
        )

        return FallbackEligibilityDecision(
            reason,
            resource_failure,
        )

    if snapshot.get_loaded(candidate) is None:
        return FallbackEligibilityDecision(
            FallbackEligibilityReason.CANDIDATE_NOT_RESIDENT
        )

    return FallbackEligibilityDecision(
        FallbackEligibilityReason.ELIGIBLE
    )

# ============================================================
# Fallback context and execution deadline validation
# ============================================================

class FallbackBudgetReason(str, Enum):
    ELIGIBLE = "eligible"
    PLAN_BLOCKED = "plan_blocked"
    CONTEXT_BUDGET_EXCEEDED = "context_budget_exceeded"
    MODEL_CONTEXT_UNSUPPORTED = "model_context_unsupported"
    EXECUTION_DEADLINE_EXCEEDED = "execution_deadline_exceeded"


@dataclass(frozen=True)
class FallbackBudgetDecision:
    """Budget validation result, not inference authorization."""

    reason: FallbackBudgetReason

    def __post_init__(self) -> None:
        if not isinstance(self.reason, FallbackBudgetReason):
            raise TypeError("Invalid fallback budget reason.")

    @property
    def eligible(self) -> bool:
        return self.reason is FallbackBudgetReason.ELIGIBLE

    @property
    def production_approved(self) -> bool:
        return False

    def to_dict(self) -> dict:
        return {
            "eligible": self.eligible,
            "reason": self.reason.value,
            "production_approved": self.production_approved,
        }


def evaluate_fallback_budget(
    plan: FallbackPlan,
    prompt: str,
    *,
    num_ctx: int,
    num_predict: int,
) -> FallbackBudgetDecision:
    """Validate the actual prompt and shared execution deadline."""

    from src.llm_client import (
        OllamaClient,
        LLMContextBudgetError,
    )
    from src.execution_budget import remaining_budget

    if not isinstance(plan, FallbackPlan):
        raise TypeError("Invalid fallback plan.")

    if type(prompt) is not str:
        raise TypeError("Invalid fallback prompt.")

    if not prompt.strip():
        raise ValueError("Fallback prompt cannot be empty.")

    if type(num_ctx) is not int:
        raise TypeError("Invalid fallback context size.")

    if type(num_predict) is not int:
        raise TypeError("Invalid fallback output size.")

    if num_ctx <= 0 or num_predict <= 0:
        raise ValueError("Fallback token limits must be positive.")

    if not plan.candidate_selected:
        return FallbackBudgetDecision(
            FallbackBudgetReason.PLAN_BLOCKED
        )

    try:
        remaining_budget()
    except TimeoutError:
        return FallbackBudgetDecision(
            FallbackBudgetReason.EXECUTION_DEADLINE_EXCEEDED
        )

    capability = get_model_capability(plan.candidate_model)

    if num_ctx > capability.supported_context:
        return FallbackBudgetDecision(
            FallbackBudgetReason.MODEL_CONTEXT_UNSUPPORTED
        )

    if num_predict + 512 >= num_ctx:
        return FallbackBudgetDecision(
            FallbackBudgetReason.CONTEXT_BUDGET_EXCEEDED
        )

    client = OllamaClient(
        model=plan.candidate_model,
        num_ctx=num_ctx,
        num_predict=num_predict,
        max_retries=0,
    )

    try:
        client.validate_context_budget(prompt)
    except LLMContextBudgetError:
        return FallbackBudgetDecision(
            FallbackBudgetReason.CONTEXT_BUDGET_EXCEEDED
        )

    try:
        remaining_budget()
    except TimeoutError:
        return FallbackBudgetDecision(
            FallbackBudgetReason.EXECUTION_DEADLINE_EXCEEDED
        )

    return FallbackBudgetDecision(
        FallbackBudgetReason.ELIGIBLE
    )

# ============================================================
# Combined fallback safety gate
# ============================================================

class FallbackSafetyReason(str, Enum):
    ELIGIBLE = "eligible"
    BUDGET_REJECTED = "budget_rejected"
    RUNTIME_REJECTED = "runtime_rejected"


@dataclass(frozen=True)
class FallbackSafetyDecision:
    """Combined safety evidence, not inference authorization."""

    reason: FallbackSafetyReason
    budget: FallbackBudgetDecision
    runtime: FallbackEligibilityDecision | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.reason, FallbackSafetyReason):
            raise TypeError("Invalid fallback safety reason.")

        if not isinstance(self.budget, FallbackBudgetDecision):
            raise TypeError("Invalid fallback budget decision.")

        if self.runtime is not None and not isinstance(
            self.runtime, FallbackEligibilityDecision
        ):
            raise TypeError("Invalid fallback runtime decision.")

        if self.reason is FallbackSafetyReason.ELIGIBLE:
            if (
                not self.budget.eligible
                or self.runtime is None
                or not self.runtime.eligible
            ):
                raise ValueError("Incomplete fallback safety validation.")

        elif self.reason is FallbackSafetyReason.BUDGET_REJECTED:
            if self.budget.eligible or self.runtime is not None:
                raise ValueError("Inconsistent budget rejection.")

        elif self.reason is FallbackSafetyReason.RUNTIME_REJECTED:
            if (
                not self.budget.eligible
                or self.runtime is None
                or self.runtime.eligible
            ):
                raise ValueError("Inconsistent runtime rejection.")

    @property
    def eligible(self) -> bool:
        return self.reason is FallbackSafetyReason.ELIGIBLE

    @property
    def production_approved(self) -> bool:
        return False

    def to_dict(self) -> dict:
        return {
            "eligible": self.eligible,
            "reason": self.reason.value,
            "budget": self.budget.to_dict(),
            "runtime": (
                self.runtime.to_dict()
                if self.runtime is not None
                else None
            ),
            "production_approved": self.production_approved,
        }


def evaluate_fallback_safety(
    plan: FallbackPlan,
    mode: RoutingMode,
    policy: FallbackPolicy,
    snapshot: RuntimeSnapshot,
    prompt: str,
    *,
    num_ctx: int,
    num_predict: int,
) -> FallbackSafetyDecision:
    """Require both budget and runtime checks before recovery."""

    from src.execution_budget import remaining_budget

    if not isinstance(plan, FallbackPlan):
        raise TypeError("Invalid fallback plan.")

    if not isinstance(mode, RoutingMode):
        raise TypeError("Invalid fallback routing mode.")

    if not isinstance(policy, FallbackPolicy):
        raise TypeError("Invalid fallback policy.")

    if not isinstance(snapshot, RuntimeSnapshot):
        raise TypeError("Invalid runtime snapshot.")

    budget = evaluate_fallback_budget(
        plan,
        prompt,
        num_ctx=num_ctx,
        num_predict=num_predict,
    )

    if not budget.eligible:
        return FallbackSafetyDecision(
            reason=FallbackSafetyReason.BUDGET_REJECTED,
            budget=budget,
        )

    runtime = evaluate_fallback_eligibility(
        plan,
        mode,
        policy,
        snapshot,
    )

    if not runtime.eligible:
        return FallbackSafetyDecision(
            reason=FallbackSafetyReason.RUNTIME_REJECTED,
            budget=budget,
            runtime=runtime,
        )

    try:
        remaining_budget()
    except TimeoutError:
        return FallbackSafetyDecision(
            reason=FallbackSafetyReason.BUDGET_REJECTED,
            budget=FallbackBudgetDecision(
                FallbackBudgetReason.EXECUTION_DEADLINE_EXCEEDED
            ),
        )

    return FallbackSafetyDecision(
        reason=FallbackSafetyReason.ELIGIBLE,
        budget=budget,
        runtime=runtime,
    )

# ============================================================
# Bounded fallback attempt controller
# ============================================================

class FallbackExecutionStatus(str, Enum):
    READY = "ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class FallbackExecutionError(RuntimeError):
    """Invalid fallback execution lifecycle transition."""


class FallbackAttemptController:
    """Single-use controller for one logical fallback operation."""

    def __init__(self, policy: FallbackPolicy) -> None:
        from threading import Lock

        if not isinstance(policy, FallbackPolicy):
            raise TypeError("Invalid fallback execution policy.")

        self._policy = policy
        self._status = FallbackExecutionStatus.READY
        self._attempts_used = 0
        self._client_claimed = False
        self._lock = Lock()

    @property
    def status(self) -> FallbackExecutionStatus:
        with self._lock:
            return self._status

    @property
    def attempts_used(self) -> int:
        with self._lock:
            return self._attempts_used

    @property
    def remaining_attempts(self) -> int:
        with self._lock:
            if not self._policy.enabled:
                return 0

            return max(
                0,
                self._policy.max_fallback_attempts
                - self._attempts_used,
            )

    @property
    def production_approved(self) -> bool:
        return False

    def begin(
        self,
        plan: FallbackPlan,
        safety: FallbackSafetyDecision,
    ) -> None:
        """Consume one attempt after preliminary safety validation."""

        from src.execution_budget import remaining_budget

        if not isinstance(plan, FallbackPlan):
            raise TypeError("Invalid fallback execution plan.")

        if not isinstance(safety, FallbackSafetyDecision):
            raise TypeError("Invalid fallback safety decision.")

        with self._lock:
            if not self._policy.enabled:
                raise FallbackExecutionError(
                    "Fallback execution is disabled."
                )

            if self._status is not FallbackExecutionStatus.READY:
                raise FallbackExecutionError(
                    "Fallback controller cannot be reused."
                )

            if self._attempts_used >= self._policy.max_fallback_attempts:
                raise FallbackExecutionError(
                    "Fallback attempt limit reached."
                )

            if not plan.candidate_selected:
                raise FallbackExecutionError(
                    "Fallback plan is blocked."
                )

            if not safety.eligible:
                raise FallbackExecutionError(
                    "Fallback safety validation rejected."
                )

            remaining_budget()

            self._attempts_used += 1
            self._status = FallbackExecutionStatus.RUNNING

    def claim_client(self) -> None:
        """Permit exactly one fallback client per consumed attempt."""

        with self._lock:
            if self._status is not FallbackExecutionStatus.RUNNING:
                raise FallbackExecutionError(
                    "No active fallback attempt."
                )

            if self._client_claimed:
                raise FallbackExecutionError(
                    "Fallback client already claimed."
                )

            self._client_claimed = True

    def finish(self, *, success: bool) -> None:
        """Finalize the consumed attempt without permitting reuse."""

        if type(success) is not bool:
            raise TypeError("Invalid fallback execution outcome.")

        with self._lock:
            if self._status is not FallbackExecutionStatus.RUNNING:
                raise FallbackExecutionError(
                    "No active fallback attempt."
                )

            self._status = (
                FallbackExecutionStatus.SUCCEEDED
                if success
                else FallbackExecutionStatus.FAILED
            )

    def to_dict(self) -> dict:
        with self._lock:
            remaining = (
                max(
                    0,
                    self._policy.max_fallback_attempts
                    - self._attempts_used,
                )
                if self._policy.enabled
                else 0
            )

            return {
                "status": self._status.value,
                "attempts_used": self._attempts_used,
                "remaining_attempts": remaining,
                "production_approved": False,
            }

# ============================================================
# Guarded fallback client construction
# ============================================================

def build_guarded_fallback_client(
    plan: FallbackPlan,
    mode: RoutingMode,
    policy: FallbackPolicy,
    primary_client,
    snapshot_provider,
    controller: FallbackAttemptController,
):
    """Construct an isolated client with mandatory fresh admission."""

    from src.llm_client import OllamaClient, LLMAdmissionError
    from src.execution_budget import remaining_budget
    from threading import Lock

    if type(plan) is not FallbackPlan:
        raise TypeError("Invalid fallback plan.")

    if not isinstance(mode, RoutingMode):
        raise TypeError("Invalid fallback routing mode.")

    if type(policy) is not FallbackPolicy:
        raise TypeError("Invalid fallback policy.")

    if type(primary_client) is not OllamaClient:
        raise TypeError("Invalid primary Ollama client.")

    if not callable(snapshot_provider):
        raise TypeError("Invalid runtime snapshot provider.")

    if type(controller) is not FallbackAttemptController:
        raise TypeError("Invalid fallback controller.")

    if controller._policy is not policy:
        raise FallbackExecutionError("Fallback policy mismatch.")

    if controller.status is not FallbackExecutionStatus.RUNNING:
        raise FallbackExecutionError("No active fallback attempt.")

    if not plan.candidate_selected:
        raise FallbackExecutionError("Fallback plan is blocked.")

    candidate = get_fallback_candidate(
        plan.agent,
        plan.primary_model,
        mode,
        policy,
    )

    if candidate is None or candidate != plan.candidate_model:
        raise FallbackExecutionError("Fallback candidate prohibited.")

    if primary_client.model != plan.primary_model:
        raise FallbackExecutionError("Primary model mismatch.")

    if primary_client.base_url != "http://localhost:11434":
        raise FallbackExecutionError("Nonlocal primary endpoint.")

    if primary_client.admission_guard is None:
        raise FallbackExecutionError("Primary client is not guarded.")

    expected_context = primary_client.num_ctx
    expected_output = primary_client.num_predict
    expected_timeout = primary_client.timeout
    expected_primary_guard = primary_client.admission_guard

    capability = get_model_capability(candidate)

    if expected_context > capability.supported_context:
        raise FallbackExecutionError("Unsupported fallback context.")

    remaining_budget()

    controller.claim_client()

    admission_lock = Lock()
    admission_used = False

    def reject(reason: str) -> None:
        raise LLMAdmissionError(
            "Fallback admission rejected.",
            reason=reason,
        )

    def validate_configuration() -> None:
        if (
            primary_client.model != plan.primary_model
            or primary_client.base_url != "http://localhost:11434"
            or primary_client.num_ctx != expected_context
            or primary_client.num_predict != expected_output
            or primary_client.timeout != expected_timeout
            or primary_client.admission_guard is not expected_primary_guard
            or fallback_client.model != candidate
            or fallback_client.base_url != "http://localhost:11434"
            or fallback_client.num_ctx != expected_context
            or fallback_client.num_predict != expected_output
            or fallback_client.timeout != expected_timeout
            or fallback_client.max_retries != 0
            or fallback_client.admission_guard is not admission_guard
        ):
            reject("fallback_configuration_changed")

        if controller.status is not FallbackExecutionStatus.RUNNING:
            reject("fallback_attempt_inactive")

        if controller.attempts_used != 1:
            reject("fallback_attempt_invalid")

    def admission_guard(prompt: str) -> None:
        nonlocal admission_used

        with admission_lock:
            if admission_used:
                reject("fallback_admission_already_used")

            admission_used = True

        remaining_budget()
        validate_configuration()

        try:
            snapshot = snapshot_provider()
            from src.llm_client import observe_runtime_resource_snapshot
            observe_runtime_resource_snapshot(snapshot)
        except RuntimeDiscoveryError as exc:
            raise LLMAdmissionError(
                "Fallback runtime discovery unavailable.",
                reason="fallback_discovery_unavailable",
            ) from exc

        if not isinstance(snapshot, RuntimeSnapshot):
            reject("fallback_snapshot_invalid")

        validate_configuration()

        safety = evaluate_fallback_safety(
            plan,
            mode,
            policy,
            snapshot,
            prompt,
            num_ctx=expected_context,
            num_predict=expected_output,
        )

        if not safety.eligible:
            reject("fallback_safety_rejected")

        validate_configuration()
        remaining_budget()

    fallback_client = OllamaClient(
        model=candidate,
        base_url="http://localhost:11434",
        timeout=expected_timeout,
        max_retries=0,
        num_ctx=expected_context,
        num_predict=expected_output,
        admission_guard=admission_guard,
    )

    return fallback_client

# ============================================================
# Single-use guarded fallback execution
# ============================================================





def _validate_fallback_log_context(
    agent_name: str,
    request_id: str | None,
) -> None:
    """Reject unsafe recovery correlation metadata."""

    import re

    if type(agent_name) is not str or agent_name not in {
        "unknown",
        "diagnosis",
        "diagnosis_agent",
    }:
        raise ValueError("Invalid fallback agent name.")

    if request_id is not None:
        if (
            type(request_id) is not str
            or re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",
                request_id,
            ) is None
        ):
            raise ValueError("Invalid fallback request ID.")


def _log_fallback_execution(
    *,
    event: str,
    outcome: str,
    attempts_used: int,
    duration_ms: float,
    agent_name: str = "unknown",
    request_id: str | None = None,
    primary_model: str | None = None,
    fallback_model: str | None = None,
) -> None:
    """Log only allowlisted fallback execution metadata."""

    import logging
    import math

    _validate_fallback_log_context(
        agent_name,
        request_id,
    )

    allowed_models = {
        None,
        "qwen2.5:1.5b",
        "qwen2.5:3b",
    }

    for model in (primary_model, fallback_model):
        if model is not None and type(model) is not str:
            raise ValueError("Invalid fallback log model.")

        if model not in allowed_models:
            raise ValueError("Invalid fallback log model.")

    if event not in {"started", "finished"}:
        raise ValueError("Invalid fallback log event.")

    if outcome not in {
        "pending",
        "succeeded",
        "failed",
        "blocked",
        "deadline_exceeded",
    }:
        raise ValueError("Invalid fallback log outcome.")

    if type(attempts_used) is not int:
        raise TypeError("Invalid fallback attempt count.")

    if attempts_used not in {0, 1}:
        raise ValueError("Invalid fallback attempt count.")

    if (
        type(duration_ms) not in {int, float}
        or not math.isfinite(duration_ms)
        or duration_ms < 0
    ):
        raise ValueError("Invalid fallback duration.")

    logging.getLogger(__name__).info(
        "Model fallback | event=%s | outcome=%s | "
        "attempts_used=%d | duration_ms=%.3f | "
        "agent=%s | request_id=%s | "
        "primary_model=%s | fallback_model=%s",
        event,
        outcome,
        attempts_used,
        duration_ms,
        agent_name,
        request_id or "not_available",
        primary_model or "not_available",
        fallback_model or "not_available",
        extra={
            "fallback_agent_name": agent_name,
            "fallback_request_id": request_id,
            "fallback_primary_model": primary_model,
            "fallback_candidate_model": fallback_model,
            "fallback_event": event,
            "fallback_outcome": outcome,
            "fallback_attempts_used": attempts_used,
            "fallback_duration_ms": duration_ms,
        },
    )




class FallbackExecutionMetrics:
    """Thread-safe, process-local fallback execution metrics."""

    def __init__(self):
        from threading import Lock

        self._lock = Lock()
        self._started = 0
        self._active = 0
        self._outcomes = {
            "succeeded": 0,
            "failed": 0,
            "blocked": 0,
            "deadline_exceeded": 0,
        }
        self._total_duration_ms = 0.0

    def start(self) -> None:
        with self._lock:
            self._started += 1
            self._active += 1

    def finish(
        self,
        outcome: str,
        duration_ms: float,
    ) -> None:
        import math

        if type(outcome) is not str:
            raise ValueError("Invalid recovery metric outcome.")

        if outcome not in self._outcomes:
            raise ValueError("Invalid recovery metric outcome.")

        if (
            type(duration_ms) not in {int, float}
            or not math.isfinite(duration_ms)
            or duration_ms < 0
        ):
            raise ValueError("Invalid recovery metric duration.")

        with self._lock:
            if self._active == 0:
                raise RuntimeError(
                    "No active fallback execution."
                )

            self._active -= 1
            self._outcomes[outcome] += 1
            self._total_duration_ms += duration_ms

    def snapshot(self) -> dict:
        with self._lock:
            completed = sum(self._outcomes.values())

            return {
                "execution_requests": self._started,
                "active_executions": self._active,
                "completed_executions": completed,
                "successful_executions": (
                    self._outcomes["succeeded"]
                ),
                "failed_executions": (
                    self._outcomes["failed"]
                ),
                "blocked_executions": (
                    self._outcomes["blocked"]
                ),
                "deadline_exceeded": (
                    self._outcomes["deadline_exceeded"]
                ),
                "success_rate": (
                    self._outcomes["succeeded"] / completed
                    if completed else 0.0
                ),
                "total_duration_ms": (
                    self._total_duration_ms
                ),
                "average_duration_ms": (
                    self._total_duration_ms / completed
                    if completed else 0.0
                ),
                "production_approved": False,
            }


_fallback_execution_metrics = FallbackExecutionMetrics()


def get_fallback_execution_metrics() -> dict:
    """Return a detached snapshot of process-local metrics."""

    return _fallback_execution_metrics.snapshot()




def _safe_fallback_observation(operation, *args, **kwargs):
    """Isolate noncritical telemetry failures."""

    try:
        operation(*args, **kwargs)
    except Exception:
        # Never expose monitoring exception contents.
        return False

    return True


def _observe_fallback_execution(method):
    """Observe fallback execution without logging its inputs."""

    from functools import wraps
    from inspect import signature
    from time import perf_counter

    method_signature = signature(method)

    @wraps(method)
    def wrapped(*args, **kwargs):
        bound = method_signature.bind(*args, **kwargs)
        bound.apply_defaults()

        controller = bound.arguments["controller"]

        if type(controller) is not FallbackAttemptController:
            return method(*args, **kwargs)


        agent_name = bound.arguments["agent_name"]
        request_id = bound.arguments["request_id"]

        _validate_fallback_log_context(
            agent_name,
            request_id,
        )

        plan = bound.arguments["plan"]

        if type(plan) is FallbackPlan:
            primary_model = plan.primary_model
            fallback_model = plan.candidate_model
        else:
            primary_model = None
            fallback_model = None

        log_context = {
            "agent_name": agent_name,
            "request_id": request_id,
            "primary_model": primary_model,
            "fallback_model": fallback_model,
        }

        started_at = perf_counter()
        initial_attempts = controller.attempts_used
        outcome = "failed"

        _safe_fallback_observation(
            _log_fallback_execution,
            event="started",
            outcome="pending",
            attempts_used=initial_attempts,
            duration_ms=0.0,
            **log_context,
        )

        metrics = _fallback_execution_metrics
        metrics_started = _safe_fallback_observation(
            metrics.start
        )

        try:
            result = method(*args, **kwargs)

        except TimeoutError:
            outcome = "deadline_exceeded"
            raise

        except Exception:
            outcome = (
                "blocked"
                if controller.attempts_used == initial_attempts
                else "failed"
            )
            raise

        else:
            outcome = "succeeded"
            return result

        finally:
            duration_ms = (
                perf_counter() - started_at
            ) * 1000

            if metrics_started:
                _safe_fallback_observation(
                    metrics.finish,
                    outcome,
                    duration_ms,
                )

            _safe_fallback_observation(
                _log_fallback_execution,
                event="finished",
                outcome=outcome,
                attempts_used=controller.attempts_used,
                duration_ms=duration_ms,
                **log_context,
            )

    return wrapped


@_observe_fallback_execution
def execute_guarded_fallback(
    plan: FallbackPlan,
    mode: RoutingMode,
    policy: FallbackPolicy,
    primary_client,
    snapshot_provider,
    controller: FallbackAttemptController,
    prompt: str,
    response_schema,
    *,
    agent_name: str = "unknown",
    request_id: str | None = None,
):
    """Execute one structured fallback operation without recursion."""

    from pydantic import BaseModel
    from src.llm_client import OllamaClient, LLMAdmissionError
    from src.execution_budget import remaining_budget

    if type(plan) is not FallbackPlan:
        raise TypeError("Invalid fallback plan.")

    if not isinstance(mode, RoutingMode):
        raise TypeError("Invalid fallback routing mode.")

    if type(policy) is not FallbackPolicy:
        raise TypeError("Invalid fallback policy.")

    if type(primary_client) is not OllamaClient:
        raise TypeError("Invalid primary client.")

    if type(controller) is not FallbackAttemptController:
        raise TypeError("Invalid fallback controller.")

    if not callable(snapshot_provider):
        raise TypeError("Invalid runtime snapshot provider.")

    if type(prompt) is not str:
        raise TypeError("Invalid fallback prompt.")

    if not prompt.strip():
        raise ValueError("Fallback prompt cannot be empty.")

    if (
        not isinstance(response_schema, type)
        or not issubclass(response_schema, BaseModel)
    ):
        raise TypeError("Invalid fallback response schema.")

    if controller._policy is not policy:
        raise FallbackExecutionError("Fallback policy mismatch.")

    if controller.status is not FallbackExecutionStatus.READY:
        raise FallbackExecutionError(
            "Fallback controller cannot be reused."
        )

    if not policy.enabled or not plan.candidate_selected:
        raise FallbackExecutionError("Fallback execution prohibited.")

    candidate = get_fallback_candidate(
        plan.agent,
        plan.primary_model,
        mode,
        policy,
    )

    if candidate is None or candidate != plan.candidate_model:
        raise FallbackExecutionError("Fallback candidate prohibited.")

    if (
        primary_client.model != plan.primary_model
        or primary_client.base_url != "http://localhost:11434"
        or primary_client.admission_guard is None
    ):
        raise FallbackExecutionError(
            "Invalid primary client configuration."
        )

    expected_context = primary_client.num_ctx
    expected_output = primary_client.num_predict
    expected_timeout = primary_client.timeout
    expected_guard = primary_client.admission_guard

    remaining_budget()

    try:
        snapshot = snapshot_provider()
    except RuntimeDiscoveryError as exc:
        raise LLMAdmissionError(
            "Fallback runtime discovery unavailable.",
            reason="fallback_discovery_unavailable",
        ) from exc

    if not isinstance(snapshot, RuntimeSnapshot):
        raise LLMAdmissionError(
            "Invalid fallback runtime snapshot.",
            reason="fallback_snapshot_invalid",
        )

    if (
        primary_client.model != plan.primary_model
        or primary_client.base_url != "http://localhost:11434"
        or primary_client.num_ctx != expected_context
        or primary_client.num_predict != expected_output
        or primary_client.timeout != expected_timeout
        or primary_client.admission_guard is not expected_guard
    ):
        raise LLMAdmissionError(
            "Fallback configuration changed.",
            reason="fallback_configuration_changed",
        )

    safety = evaluate_fallback_safety(
        plan,
        mode,
        policy,
        snapshot,
        prompt,
        num_ctx=expected_context,
        num_predict=expected_output,
    )

    if not safety.eligible:
        raise LLMAdmissionError(
            "Fallback preliminary safety rejected.",
            reason="fallback_safety_rejected",
        )

    controller.begin(plan, safety)

    success = False

    try:
        client = build_guarded_fallback_client(
            plan,
            mode,
            policy,
            primary_client,
            snapshot_provider,
            controller,
        )

        remaining_budget()

        from src.llm_client import performance_attempt_scope
        with performance_attempt_scope('fallback'):
            result = client.generate_structured(
                prompt,
                response_schema, agent_name=agent_name, request_id=request_id)

        if not isinstance(result, response_schema):
            raise FallbackExecutionError(
                "Fallback returned an invalid structured result."
            )

        remaining_budget()

        success = True
        return result

    finally:
        controller.finish(success=success)

# ============================================================
# Trusted primary admission failure provenance
# ============================================================

class PrimaryFailureProvenance:
    """Track a single primary admission operation within trusted code."""

    def __init__(self, guard) -> None:
        from threading import Lock

        if not callable(guard):
            raise TypeError("Invalid primary admission guard.")

        self._guard = guard
        self._lock = Lock()
        self._failure = None
        self._fingerprint = None
        self._consumed = False
        self._active = False
        self._invalidated = False
        self._primary_admitted = False

    @staticmethod
    def _prompt_fingerprint(prompt: str) -> bytes:
        from hashlib import sha256

        if type(prompt) is not str:
            raise TypeError("Invalid primary admission prompt.")

        if not prompt.strip():
            raise ValueError("Primary admission prompt cannot be empty.")

        return sha256(prompt.encode("utf-8")).digest()

    def admission_guard(self, prompt: str) -> None:
        """Capture failures directly from the configured primary guard."""

        fingerprint = self._prompt_fingerprint(prompt)

        with self._lock:
            if self._active:
                self._invalidated = True
                self._failure = None
                self._fingerprint = None

                raise FallbackExecutionError(
                    "Concurrent primary admission prohibited."
                )

            if self._consumed or self._invalidated:
                raise FallbackExecutionError(
                    "Primary failure tracker is no longer usable."
                )

            if self._failure is not None:
                self._invalidated = True
                self._failure = None
                self._fingerprint = None

                raise FallbackExecutionError(
                    "Primary failure is awaiting consumption."
                )

            self._active = True

        try:
            self._guard(prompt)

        except Exception as error:
            recovery = classify_recovery_failure(error)

            with self._lock:
                if (
                    recovery.candidate_allowed
                    and not self._invalidated
                    and not self._primary_admitted
                ):
                    self._failure = error
                    self._fingerprint = fingerprint
                else:
                    self._invalidated = True

            raise

        else:
            with self._lock:
                self._primary_admitted = True

        finally:
            with self._lock:
                self._active = False

    def consume(self, error: Exception, prompt: str) -> bool:
        """Verify and consume the exact captured failure once."""

        if not isinstance(error, Exception):
            raise TypeError("Invalid primary failure.")

        fingerprint = self._prompt_fingerprint(prompt)

        with self._lock:
            if (
                self._active
                or self._consumed
                or self._invalidated
                or self._failure is None
            ):
                return False

            verified = (
                error is self._failure
                and fingerprint == self._fingerprint
                and classify_recovery_failure(
                    error
                ).candidate_allowed
            )

            self._failure = None
            self._fingerprint = None
            self._consumed = True

            return verified

    def invalidate(self) -> None:
        """Discard pending recovery evidence permanently."""

        with self._lock:
            self._failure = None
            self._fingerprint = None
            self._invalidated = True


def plan_verified_model_fallback(
    provenance: PrimaryFailureProvenance,
    request: RoutingRequest,
    primary_model: str,
    mode: RoutingMode,
    policy: FallbackPolicy,
    error: Exception,
    prompt: str,
    *,
    attempts_used: int = 0,
) -> FallbackPlan:
    """Require captured primary admission evidence before planning."""

    if type(provenance) is not PrimaryFailureProvenance:
        raise TypeError("Invalid primary failure provenance.")

    if not provenance.consume(error, prompt):
        raise FallbackExecutionError(
            "Unverified primary admission failure."
        )

    return plan_model_fallback(
        request,
        primary_model,
        mode,
        policy,
        error,
        attempts_used=attempts_used,
    )

# ============================================================
# Verified recovery execution boundary
# ============================================================

def execute_verified_recovery(
    provenance: PrimaryFailureProvenance,
    request: RoutingRequest,
    mode: RoutingMode,
    policy: FallbackPolicy,
    primary_client,
    snapshot_provider,
    controller: FallbackAttemptController,
    error: Exception,
    prompt: str,
    response_schema,
    *,
    agent_name: str = "unknown",
    request_id: str | None = None,
):
    """Connect verified primary admission failure to bounded recovery."""

    from pydantic import BaseModel
    from src.llm_client import OllamaClient
    from src.execution_budget import remaining_budget

    if type(provenance) is not PrimaryFailureProvenance:
        raise TypeError("Invalid primary failure provenance.")

    if type(request) is not RoutingRequest:
        raise TypeError("Invalid recovery routing request.")

    if not isinstance(mode, RoutingMode):
        raise TypeError("Invalid recovery routing mode.")

    if type(policy) is not FallbackPolicy:
        raise TypeError("Invalid recovery policy.")

    if type(primary_client) is not OllamaClient:
        raise TypeError("Invalid primary client.")

    if type(controller) is not FallbackAttemptController:
        raise TypeError("Invalid fallback controller.")

    if not callable(snapshot_provider):
        raise TypeError("Invalid runtime snapshot provider.")

    if not isinstance(error, Exception):
        raise TypeError("Invalid primary failure.")

    if type(prompt) is not str:
        raise TypeError("Invalid recovery prompt.")

    if not prompt.strip():
        raise ValueError("Recovery prompt cannot be empty.")

    if (
        not isinstance(response_schema, type)
        or not issubclass(response_schema, BaseModel)
    ):
        raise TypeError("Invalid recovery response schema.")

    if controller._policy is not policy:
        raise FallbackExecutionError("Fallback policy mismatch.")

    if controller.status is not FallbackExecutionStatus.READY:
        raise FallbackExecutionError(
            "Fallback controller cannot be reused."
        )

    if primary_client.base_url != "http://localhost:11434":
        raise FallbackExecutionError("Nonlocal primary endpoint.")

    if primary_client.admission_guard != provenance.admission_guard:
        raise FallbackExecutionError(
            "Primary admission provenance mismatch."
        )

    _validate_fallback_log_context(
        agent_name,
        request_id,
    )

    remaining_budget()

    plan = plan_verified_model_fallback(
        provenance,
        request,
        primary_client.model,
        mode,
        policy,
        error,
        prompt,
        attempts_used=controller.attempts_used,
    )

    if not plan.candidate_selected:
        raise FallbackExecutionError(
            f"Verified recovery blocked: {plan.reason.value}."
        )

    expected_context = primary_client.num_ctx

    def verified_snapshot_provider():
        from src.llm_client import LLMAdmissionError

        remaining_budget()

        snapshot = snapshot_provider()

        if not isinstance(snapshot, RuntimeSnapshot):
            raise LLMAdmissionError(
                "Invalid recovery runtime snapshot.",
                reason="fallback_snapshot_invalid",
            )

        resident = snapshot.get_loaded(plan.candidate_model)

        if (
            resident is not None
            and resident.context_length < expected_context
        ):
            raise LLMAdmissionError(
                "Resident fallback context is insufficient.",
                reason="fallback_resident_context_insufficient",
            )

        remaining_budget()

        return snapshot

    return execute_guarded_fallback(
        plan,
        mode,
        policy,
        primary_client,
        verified_snapshot_provider,
        controller,
        prompt,
        response_schema, agent_name=agent_name, request_id=request_id)
