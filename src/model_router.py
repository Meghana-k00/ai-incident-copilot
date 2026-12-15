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

    def __post_init__(self) -> None:
        if not isinstance(self.agent, AgentType):
            raise TypeError("Invalid agent type.")

        if not isinstance(self.mode, RoutingMode):
            raise TypeError("Invalid routing mode.")

        if not isinstance(self.status, RoutingStatus):
            raise TypeError("Invalid routing status.")

        if not isinstance(self.reason, RoutingReason):
            raise TypeError("Invalid routing reason.")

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

        if reason is None:
            reason = verify_resource_eligibility(
                model,
                snapshot,
                resource_policy,
            )

        if reason is not None:
            return RoutingDecision(
                agent=request.agent,
                mode=self.policy.mode,
                status=RoutingStatus.REJECTED,
                selected_model=None,
                reason=reason,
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


def verify_resource_eligibility(
    model: str,
    snapshot: RuntimeSnapshot,
    policy: ResourcePolicy = ResourcePolicy(),
) -> RoutingReason | None:
    """Check resource admission without executing inference."""

    get_model_capability(model)

    if not isinstance(snapshot, RuntimeSnapshot):
        raise TypeError("Invalid runtime snapshot.")

    if not isinstance(policy, ResourcePolicy):
        raise TypeError("Invalid resource policy.")

    age = time.monotonic() - snapshot.captured_at

    if age < 0 or age > policy.maximum_snapshot_age_seconds:
        return RoutingReason.RESOURCE_CONSTRAINT

    if (
        snapshot.total_memory_bytes
        < policy.minimum_total_memory_bytes
    ):
        return RoutingReason.RESOURCE_CONSTRAINT

    if snapshot.memory_free_percent is None:
        return RoutingReason.RESOURCE_CONSTRAINT

    if (
        snapshot.memory_free_percent
        < policy.minimum_memory_free_percent
    ):
        return RoutingReason.RESOURCE_CONSTRAINT

    for loaded in snapshot.loaded_models:

        if loaded.model == model:
            continue

        if loaded.model == ALLOWED_EMBEDDING_MODEL:
            installed = snapshot.get_installed(
                ALLOWED_EMBEDDING_MODEL
            )

            if (
                installed is None
                or installed.digest
                != EXPECTED_EMBEDDING_DIGEST
                or loaded.digest
                != EXPECTED_EMBEDDING_DIGEST
            ):
                return RoutingReason.MODEL_IDENTITY_MISMATCH

            continue

        # Reject other resident generation models
        # and unknown resident models.
        return RoutingReason.RESOURCE_CONSTRAINT

    return None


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
