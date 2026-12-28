"""Tests for deterministic model registration and routing."""

from dataclasses import FrozenInstanceError

import pytest

from src.model_router import (
    DEFAULT_MODEL,
    MODEL_REGISTRY,
    ModelCapability,
    get_model_capability,
    list_registered_models,
)


def test_registry_contains_expected_models():
    assert set(MODEL_REGISTRY) == {
        "qwen2.5:1.5b",
        "qwen2.5:3b",
    }


def test_default_model_preserved():
    assert DEFAULT_MODEL == "qwen2.5:3b"
    assert DEFAULT_MODEL in MODEL_REGISTRY


@pytest.mark.parametrize(
    "model",
    ["qwen2.5:1.5b", "qwen2.5:3b"],
)
def test_registered_model_capability(model):
    capability = get_model_capability(model)

    assert isinstance(capability, ModelCapability)
    assert capability.model == model
    assert capability.weight_quantization == "Q4_K_M"
    assert capability.supported_context == 32768
    assert capability.reference_num_ctx == 8192
    assert capability.reference_num_predict == 768
    assert capability.production_approved is False


@pytest.mark.parametrize(
    "model,expected",
    [
        ("qwen2.5:1.5b", 0.875),
        ("qwen2.5:3b", 0.9375),
    ],
)
def test_benchmark_success_rate(model, expected):
    capability = get_model_capability(model)
    assert capability.execution_success_rate == expected


@pytest.mark.parametrize(
    "model",
    [
        "",
        "unknown-model",
        "nomic-embed-text:latest",
        "qwen2.5:1.5b-instruct-q5_K_M",
        "qwen2.5:1.5b-instruct-q8_0",
        " qwen2.5:3b ",
        "QWEN2.5:3B",
    ],
)
def test_unregistered_model_rejected(model):
    with pytest.raises(ValueError):
        get_model_capability(model)


@pytest.mark.parametrize(
    "model",
    [None, 123, True, [], {}],
)
def test_invalid_model_type_rejected(model):
    with pytest.raises(TypeError):
        get_model_capability(model)


def test_registry_is_read_only():
    with pytest.raises(TypeError):
        MODEL_REGISTRY["unknown"] = MODEL_REGISTRY[DEFAULT_MODEL]


def test_capability_is_immutable():
    capability = get_model_capability(DEFAULT_MODEL)

    with pytest.raises(FrozenInstanceError):
        capability.production_approved = True


def test_registered_model_order_is_deterministic():
    assert list_registered_models() == (
        "qwen2.5:1.5b",
        "qwen2.5:3b",
    )


def test_registry_identity_consistency():
    for model, capability in MODEL_REGISTRY.items():
        assert model == capability.model
        assert len(capability.digest_prefix) == 12
        assert all(
            char in "0123456789abcdef"
            for char in capability.digest_prefix
        )


def test_reference_context_configuration():
    for capability in MODEL_REGISTRY.values():
        assert (
            0 < capability.reference_num_predict
            < capability.reference_num_ctx
            <= capability.supported_context
        )


def test_benchmark_measurement_boundaries():
    for capability in MODEL_REGISTRY.values():
        assert capability.benchmark_executions > 0
        assert (
            0 <= capability.benchmark_successes
            <= capability.benchmark_executions
        )
        assert capability.median_latency_seconds > 0
        assert capability.generation_tokens_per_second > 0
        assert capability.storage_mb > 0


def test_no_production_model_approved():
    assert not any(
        capability.production_approved
        for capability in MODEL_REGISTRY.values()
    )


from src.model_router import (
    AgentType,
    RoutingMode,
    RoutingStatus,
    RoutingReason,
    RoutingPolicy,
    RoutingRequest,
    RoutingDecision,
)


def test_default_routing_policy():
    policy = RoutingPolicy()

    assert policy.mode is RoutingMode.STATIC
    assert policy.default_model == DEFAULT_MODEL


def test_experimental_routing_policy():
    policy = RoutingPolicy(
        mode=RoutingMode.EXPERIMENTAL,
    )

    assert policy.mode is RoutingMode.EXPERIMENTAL


@pytest.mark.parametrize(
    "mode",
    ["static", "production", None, True, 123],
)
def test_invalid_routing_mode(mode):
    with pytest.raises(TypeError):
        RoutingPolicy(mode=mode)


@pytest.mark.parametrize(
    "model",
    ["unknown", "", "nomic-embed-text:latest"],
)
def test_invalid_policy_model(model):
    with pytest.raises(ValueError):
        RoutingPolicy(default_model=model)


@pytest.mark.parametrize("agent", list(AgentType))
def test_valid_routing_request(agent):
    request = RoutingRequest(agent=agent)

    assert request.agent is agent


@pytest.mark.parametrize(
    "agent",
    ["evidence", "unknown", None, True, 123],
)
def test_invalid_routing_request(agent):
    with pytest.raises(TypeError):
        RoutingRequest(agent=agent)


def make_routing_decision(**overrides):
    values = {
        "agent": AgentType.DIAGNOSIS,
        "mode": RoutingMode.EXPERIMENTAL,
        "status": RoutingStatus.SELECTED,
        "selected_model": "qwen2.5:1.5b",
        "reason": RoutingReason.AGENT_PREFERENCE,
    }

    values.update(overrides)

    return RoutingDecision(**values)


def test_valid_experimental_decision():
    decision = make_routing_decision()

    assert decision.selected_model == "qwen2.5:1.5b"
    assert decision.production_approved is False


def test_valid_static_decision():
    decision = make_routing_decision(
        mode=RoutingMode.STATIC,
        selected_model=DEFAULT_MODEL,
        reason=RoutingReason.STATIC_MODEL,
    )

    assert decision.selected_model == DEFAULT_MODEL


@pytest.mark.parametrize(
    "reason",
    [
        RoutingReason.NO_ELIGIBLE_MODEL,
        RoutingReason.MODEL_UNAVAILABLE,
        RoutingReason.CONTEXT_BUDGET_EXCEEDED,
        RoutingReason.MODEL_IDENTITY_MISMATCH,
        RoutingReason.RESOURCE_CONSTRAINT,
    ],
)
def test_valid_rejected_decision(reason):
    decision = make_routing_decision(
        status=RoutingStatus.REJECTED,
        selected_model=None,
        reason=reason,
    )

    assert decision.selected_model is None
    assert decision.production_approved is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"selected_model": None},
        {"selected_model": "unknown"},
        {"selected_model": "nomic-embed-text:latest"},
        {"reason": RoutingReason.MODEL_UNAVAILABLE},
        {"reason": RoutingReason.STATIC_MODEL},
        {"mode": RoutingMode.STATIC},
        {"status": RoutingStatus.REJECTED},
        {
            "status": RoutingStatus.REJECTED,
            "selected_model": None,
        },
        {
            "status": RoutingStatus.REJECTED,
            "reason": RoutingReason.RESOURCE_CONSTRAINT,
        },
    ],
)
def test_inconsistent_routing_decision(overrides):
    with pytest.raises(ValueError):
        make_routing_decision(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"agent": "diagnosis"},
        {"mode": "experimental"},
        {"status": "selected"},
        {"reason": "agent_preference"},
    ],
)
def test_invalid_decision_enum_types(overrides):
    with pytest.raises(TypeError):
        make_routing_decision(**overrides)


def test_routing_decision_serialization():
    decision = make_routing_decision()

    assert decision.to_dict() == {
        "agent": "diagnosis",
        "mode": "experimental",
        "status": "selected",
        "selected_model": "qwen2.5:1.5b",
        "reason": "agent_preference",
        "production_approved": False,
    }


def test_routing_policy_is_immutable():
    policy = RoutingPolicy()

    with pytest.raises(FrozenInstanceError):
        policy.mode = RoutingMode.EXPERIMENTAL


def test_routing_request_is_immutable():
    request = RoutingRequest(agent=AgentType.EVIDENCE)

    with pytest.raises(FrozenInstanceError):
        request.agent = AgentType.DIAGNOSIS


def test_routing_decision_is_immutable():
    decision = make_routing_decision()

    with pytest.raises(FrozenInstanceError):
        decision.selected_model = DEFAULT_MODEL


def test_production_approval_cannot_be_supplied():
    with pytest.raises(TypeError):
        make_routing_decision(
            production_approved=True,
        )


from src.model_router import (
    AGENT_MODEL_PREFERENCES,
    ModelRouter,
)


def test_default_router_policy():
    router = ModelRouter()

    assert router.policy.mode is RoutingMode.STATIC
    assert router.policy.default_model == DEFAULT_MODEL


@pytest.mark.parametrize("agent", list(AgentType))
def test_static_model_selection(agent):
    router = ModelRouter()

    decision = router.select(
        RoutingRequest(agent=agent)
    )

    assert decision.agent is agent
    assert decision.mode is RoutingMode.STATIC
    assert decision.status is RoutingStatus.SELECTED
    assert decision.selected_model == DEFAULT_MODEL
    assert decision.reason is RoutingReason.STATIC_MODEL
    assert decision.production_approved is False


@pytest.mark.parametrize("agent", list(AgentType))
def test_custom_static_model_selection(agent):
    router = ModelRouter(
        policy=RoutingPolicy(
            default_model="qwen2.5:1.5b",
        )
    )

    decision = router.select(
        RoutingRequest(agent=agent)
    )

    assert decision.selected_model == "qwen2.5:1.5b"
    assert decision.reason is RoutingReason.STATIC_MODEL


@pytest.mark.parametrize(
    "agent,expected_model",
    [
        (AgentType.EVIDENCE, "qwen2.5:3b"),
        (AgentType.DIAGNOSIS, "qwen2.5:1.5b"),
        (AgentType.REMEDIATION, "qwen2.5:3b"),
    ],
)
def test_experimental_agent_selection(
    agent,
    expected_model,
):
    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        )
    )

    decision = router.select(
        RoutingRequest(agent=agent)
    )

    assert decision.agent is agent
    assert decision.mode is RoutingMode.EXPERIMENTAL
    assert decision.status is RoutingStatus.SELECTED
    assert decision.selected_model == expected_model
    assert decision.reason is RoutingReason.AGENT_PREFERENCE
    assert decision.production_approved is False


@pytest.mark.parametrize("agent", list(AgentType))
def test_experimental_selection_is_deterministic(agent):
    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        )
    )

    request = RoutingRequest(agent=agent)
    reference = router.select(request)

    for _ in range(10):
        assert router.select(request) == reference


@pytest.mark.parametrize(
    "policy",
    [None, {}, "static", True, 123],
)
def test_router_rejects_invalid_policy(policy):
    with pytest.raises(TypeError):
        ModelRouter(policy=policy)


@pytest.mark.parametrize(
    "request_value",
    [None, {}, "diagnosis", True, 123],
)
def test_router_rejects_invalid_request(request_value):
    with pytest.raises(TypeError):
        ModelRouter().select(request_value)


def test_all_agents_have_preferences():
    assert set(AGENT_MODEL_PREFERENCES) == set(AgentType)


def test_all_preferences_are_registered():
    assert all(
        model in MODEL_REGISTRY
        for model in AGENT_MODEL_PREFERENCES.values()
    )


def test_agent_preferences_are_immutable():
    with pytest.raises(TypeError):
        AGENT_MODEL_PREFERENCES[AgentType.DIAGNOSIS] = DEFAULT_MODEL


def test_router_is_immutable():
    router = ModelRouter()

    with pytest.raises(FrozenInstanceError):
        router.policy = RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        )


def test_missing_preference_rejected(monkeypatch):
    import src.model_router as module

    monkeypatch.setattr(
        module,
        "AGENT_MODEL_PREFERENCES",
        {},
    )

    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        )
    )

    decision = router.select(
        RoutingRequest(agent=AgentType.DIAGNOSIS)
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.selected_model is None
    assert decision.reason is RoutingReason.NO_ELIGIBLE_MODEL


def test_static_selection_independent_of_preferences(monkeypatch):
    import src.model_router as module

    monkeypatch.setattr(
        module,
        "AGENT_MODEL_PREFERENCES",
        {},
    )

    decision = ModelRouter().select(
        RoutingRequest(agent=AgentType.DIAGNOSIS)
    )

    assert decision.selected_model == DEFAULT_MODEL


def test_experimental_preference_independent_of_default():
    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
            default_model="qwen2.5:1.5b",
        )
    )

    decision = router.select(
        RoutingRequest(agent=AgentType.EVIDENCE)
    )

    assert decision.selected_model == "qwen2.5:3b"


def test_router_does_not_execute_inference(monkeypatch):
    from src.llm_client import OllamaClient

    def forbidden(*args, **kwargs):
        pytest.fail("Routing must not execute inference.")

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        forbidden,
    )

    for mode in RoutingMode:
        router = ModelRouter(
            policy=RoutingPolicy(mode=mode)
        )

        for agent in AgentType:
            decision = router.select(
                RoutingRequest(agent=agent)
            )

            assert decision.status is RoutingStatus.SELECTED


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize("agent", list(AgentType))
def test_context_eligible_selection(mode, agent):
    router = ModelRouter(
        policy=RoutingPolicy(mode=mode)
    )

    request = RoutingRequest(agent=agent)

    decision = router.select_for_prompt(
        request,
        "Database connection timeout.",
    )

    assert decision == router.select(request)
    assert decision.status is RoutingStatus.SELECTED


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize("agent", list(AgentType))
def test_context_budget_rejection(mode, agent):
    router = ModelRouter(
        policy=RoutingPolicy(mode=mode)
    )

    decision = router.select_for_prompt(
        RoutingRequest(agent=agent),
        "x" * 7000,
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.selected_model is None
    assert (
        decision.reason
        is RoutingReason.CONTEXT_BUDGET_EXCEEDED
    )


@pytest.mark.parametrize(
    "num_ctx,num_predict,prompt_size,expected",
    [
        (8192, 768, 6911, RoutingStatus.SELECTED),
        (8192, 768, 6912, RoutingStatus.SELECTED),
        (8192, 768, 6913, RoutingStatus.REJECTED),
        (8192, 256, 7424, RoutingStatus.SELECTED),
        (8192, 256, 7425, RoutingStatus.REJECTED),
        (4096, 256, 3328, RoutingStatus.SELECTED),
        (4096, 256, 3329, RoutingStatus.REJECTED),
        (2048, 768, 768, RoutingStatus.SELECTED),
        (2048, 768, 769, RoutingStatus.REJECTED),
    ],
)
def test_context_budget_boundaries(
    num_ctx,
    num_predict,
    prompt_size,
    expected,
):
    decision = ModelRouter().select_for_prompt(
        RoutingRequest(agent=AgentType.DIAGNOSIS),
        "x" * prompt_size,
        num_ctx=num_ctx,
        num_predict=num_predict,
    )

    assert decision.status is expected


def test_context_eligibility_preserves_utf8_estimation():
    router = ModelRouter()
    request = RoutingRequest(agent=AgentType.DIAGNOSIS)

    accepted = router.select_for_prompt(
        request,
        "é" * 3456,
    )

    rejected = router.select_for_prompt(
        request,
        "é" * 3457,
    )

    assert accepted.status is RoutingStatus.SELECTED
    assert rejected.status is RoutingStatus.REJECTED


@pytest.mark.parametrize(
    "prompt",
    [None, 123, True, [], {}],
)
def test_context_selection_rejects_invalid_prompt(prompt):
    with pytest.raises(TypeError):
        ModelRouter().select_for_prompt(
            RoutingRequest(agent=AgentType.EVIDENCE),
            prompt,
        )


@pytest.mark.parametrize(
    "configuration",
    [
        {"num_ctx": True},
        {"num_ctx": "8192"},
        {"num_ctx": 8192.0},
        {"num_predict": True},
        {"num_predict": "768"},
        {"num_predict": 768.0},
    ],
)
def test_context_selection_rejects_invalid_types(
    configuration,
):
    with pytest.raises(TypeError):
        ModelRouter().select_for_prompt(
            RoutingRequest(agent=AgentType.EVIDENCE),
            "Database timeout.",
            **configuration,
        )


@pytest.mark.parametrize(
    "configuration",
    [
        {"num_ctx": 1024},
        {"num_ctx": 65536},
        {"num_predict": 0},
        {"num_predict": -1},
        {"num_ctx": 4096, "num_predict": 4096},
    ],
)
def test_context_selection_rejects_invalid_configuration(
    configuration,
):
    with pytest.raises(ValueError):
        ModelRouter().select_for_prompt(
            RoutingRequest(agent=AgentType.EVIDENCE),
            "Database timeout.",
            **configuration,
        )


def test_context_selection_reuses_client_validation(
    monkeypatch,
):
    from src.llm_client import OllamaClient

    original = OllamaClient.validate_context_budget
    calls = []

    def capture(client, prompt):
        calls.append(
            (
                client.model,
                client.num_ctx,
                client.num_predict,
                prompt,
            )
        )
        return original(client, prompt)

    monkeypatch.setattr(
        OllamaClient,
        "validate_context_budget",
        capture,
    )

    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        )
    )

    router.select_for_prompt(
        RoutingRequest(agent=AgentType.DIAGNOSIS),
        "Test prompt",
    )

    assert calls == [
        ("qwen2.5:1.5b", 8192, 768, "Test prompt")
    ]


def test_context_rejection_does_not_fallback():
    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        )
    )

    decision = router.select_for_prompt(
        RoutingRequest(agent=AgentType.DIAGNOSIS),
        "x" * 7000,
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.selected_model is None


def test_context_selection_preserves_missing_preference(
    monkeypatch,
):
    import src.model_router as module

    monkeypatch.setattr(
        module,
        "AGENT_MODEL_PREFERENCES",
        {},
    )

    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        )
    )

    decision = router.select_for_prompt(
        RoutingRequest(agent=AgentType.DIAGNOSIS),
        "Test prompt",
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.reason is RoutingReason.NO_ELIGIBLE_MODEL


def test_context_selection_does_not_execute_inference(
    monkeypatch,
):
    from src.llm_client import OllamaClient

    def forbidden(*args, **kwargs):
        pytest.fail("Context routing must not execute inference.")

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        forbidden,
    )

    router = ModelRouter()
    request = RoutingRequest(agent=AgentType.EVIDENCE)

    assert router.select_for_prompt(
        request,
        "Short prompt",
    ).status is RoutingStatus.SELECTED

    assert router.select_for_prompt(
        request,
        "x" * 10000,
    ).status is RoutingStatus.REJECTED


from src.model_router import (
    InstalledModel,
    LoadedModel,
    RuntimeSnapshot,
)


RUNTIME_TEST_DIGEST = (
    "65ec06548149b04c096a120e4a6da9d4017"
    "ea809c91734ea5631e89f96ddc57b"
)


def make_installed_model(**overrides):
    values = {
        "model": "qwen2.5:1.5b",
        "digest": RUNTIME_TEST_DIGEST,
        "size_bytes": 986061892,
        "quantization": "Q4_K_M",
        "supported_context": 32768,
    }

    values.update(overrides)
    return InstalledModel(**values)


def make_loaded_model(**overrides):
    values = {
        "model": "qwen2.5:1.5b",
        "digest": RUNTIME_TEST_DIGEST,
        "size_bytes": 1400000000,
        "size_vram_bytes": 1200000000,
        "context_length": 8192,
    }

    values.update(overrides)
    return LoadedModel(**values)


def make_runtime_snapshot(**overrides):
    values = {
        "installed_models": (make_installed_model(),),
        "loaded_models": (),
        "total_memory_bytes": 8589934592,
        "memory_free_percent": 67,
    }

    values.update(overrides)
    return RuntimeSnapshot(**values)


def test_valid_installed_model():
    model = make_installed_model()

    assert model.model == "qwen2.5:1.5b"
    assert len(model.digest) == 64
    assert model.supported_context == 32768


def test_valid_loaded_model():
    model = make_loaded_model()

    assert model.context_length == 8192
    assert model.size_vram_bytes == 1200000000


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"model": ""}, ValueError),
        ({"model": " model "}, ValueError),
        ({"model": None}, TypeError),
        ({"digest": "abc"}, ValueError),
        ({"digest": "g" * 64}, ValueError),
        ({"digest": "A" * 64}, ValueError),
        ({"digest": None}, TypeError),
        ({"size_bytes": 0}, ValueError),
        ({"size_bytes": -1}, ValueError),
        ({"size_bytes": True}, TypeError),
        ({"size_bytes": 1.5}, TypeError),
        ({"quantization": ""}, ValueError),
        ({"quantization": " "}, ValueError),
        ({"quantization": None}, TypeError),
        ({"supported_context": 0}, ValueError),
        ({"supported_context": True}, TypeError),
    ],
)
def test_invalid_installed_model(overrides, error):
    with pytest.raises(error):
        make_installed_model(**overrides)


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"model": ""}, ValueError),
        ({"digest": "abc"}, ValueError),
        ({"size_bytes": 0}, ValueError),
        ({"size_vram_bytes": -1}, ValueError),
        ({"size_vram_bytes": True}, TypeError),
        ({"context_length": 0}, ValueError),
        ({"context_length": None}, TypeError),
    ],
)
def test_invalid_loaded_model(overrides, error):
    with pytest.raises(error):
        make_loaded_model(**overrides)


def test_loaded_model_allows_zero_vram():
    model = make_loaded_model(size_vram_bytes=0)

    assert model.size_vram_bytes == 0


def test_runtime_snapshot_without_loaded_models():
    snapshot = make_runtime_snapshot()

    assert len(snapshot.installed_models) == 1
    assert len(snapshot.loaded_models) == 0
    assert snapshot.total_memory_bytes == 8589934592


def test_runtime_snapshot_without_memory_pressure():
    snapshot = make_runtime_snapshot(
        memory_free_percent=None
    )

    assert snapshot.memory_free_percent is None


@pytest.mark.parametrize("percent", [0, 67, 100])
def test_valid_memory_percentage(percent):
    snapshot = make_runtime_snapshot(
        memory_free_percent=percent
    )

    assert snapshot.memory_free_percent == percent


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"installed_models": []}, TypeError),
        ({"loaded_models": []}, TypeError),
        ({"installed_models": ("model",)}, TypeError),
        ({"loaded_models": ("model",)}, TypeError),
        ({"total_memory_bytes": 0}, ValueError),
        ({"total_memory_bytes": -1}, ValueError),
        ({"total_memory_bytes": True}, TypeError),
        ({"memory_free_percent": -1}, ValueError),
        ({"memory_free_percent": 101}, ValueError),
        ({"memory_free_percent": True}, TypeError),
        ({"memory_free_percent": 67.5}, TypeError),
    ],
)
def test_invalid_runtime_snapshot(overrides, error):
    with pytest.raises(error):
        make_runtime_snapshot(**overrides)


def test_duplicate_installed_models_rejected():
    model = make_installed_model()

    with pytest.raises(ValueError):
        make_runtime_snapshot(
            installed_models=(model, model)
        )


def test_duplicate_loaded_models_rejected():
    model = make_loaded_model()

    with pytest.raises(ValueError):
        make_runtime_snapshot(
            loaded_models=(model, model)
        )


def test_installed_model_lookup():
    snapshot = make_runtime_snapshot()

    assert snapshot.get_installed(
        "qwen2.5:1.5b"
    ) == make_installed_model()


def test_missing_installed_model_lookup():
    snapshot = make_runtime_snapshot()

    assert snapshot.get_installed("unknown") is None


def test_loaded_model_lookup():
    model = make_loaded_model()

    snapshot = make_runtime_snapshot(
        loaded_models=(model,)
    )

    assert snapshot.get_loaded(model.model) == model


def test_missing_loaded_model_lookup():
    snapshot = make_runtime_snapshot()

    assert snapshot.get_loaded("qwen2.5:1.5b") is None


@pytest.mark.parametrize(
    "factory,field,value",
    [
        (make_installed_model, "size_bytes", 1),
        (make_loaded_model, "context_length", 2048),
        (make_runtime_snapshot, "memory_free_percent", 100),
    ],
)
def test_runtime_records_are_immutable(
    factory,
    field,
    value,
):
    record = factory()

    with pytest.raises(FrozenInstanceError):
        setattr(record, field, value)


from src.model_router import (
    OllamaRuntimeDiscovery,
    RuntimeDiscoveryError,
)


def make_installed_payload(**overrides):
    record = {
        "name": "qwen2.5:1.5b",
        "model": "qwen2.5:1.5b",
        "digest": RUNTIME_TEST_DIGEST,
        "size": 986061892,
        "details": {
            "quantization_level": "Q4_K_M",
            "context_length": 32768,
        },
    }

    record.update(overrides)
    return record


def make_loaded_payload(**overrides):
    record = {
        "name": "qwen2.5:1.5b",
        "model": "qwen2.5:1.5b",
        "digest": RUNTIME_TEST_DIGEST,
        "size": 1400000000,
        "size_vram": 1200000000,
        "context_length": 8192,
    }

    record.update(overrides)
    return record


def mock_discovery(
    monkeypatch,
    installed,
    loaded,
):
    calls = []

    def fetch(self, endpoint):
        calls.append(endpoint)

        if endpoint == "/api/tags":
            return {"models": installed}

        if endpoint == "/api/ps":
            return {"models": loaded}

        pytest.fail("Unexpected discovery endpoint.")

    monkeypatch.setattr(
        OllamaRuntimeDiscovery,
        "_fetch",
        fetch,
    )

    return calls


def test_discovery_default_timeout():
    assert OllamaRuntimeDiscovery().timeout == 5


@pytest.mark.parametrize(
    "timeout,error",
    [
        (0, ValueError),
        (-1, ValueError),
        (True, TypeError),
        (1.5, TypeError),
        (None, TypeError),
    ],
)
def test_invalid_discovery_timeout(timeout, error):
    with pytest.raises(error):
        OllamaRuntimeDiscovery(timeout=timeout)


def test_discover_installed_and_loaded_models(
    monkeypatch,
):
    calls = mock_discovery(
        monkeypatch,
        [make_installed_payload()],
        [make_loaded_payload()],
    )

    snapshot = OllamaRuntimeDiscovery().discover(
        total_memory_bytes=8589934592,
        memory_free_percent=67,
    )

    assert snapshot.installed_models == (
        make_installed_model(),
    )

    assert snapshot.loaded_models == (
        make_loaded_model(),
    )

    assert snapshot.memory_free_percent == 67
    assert calls == ["/api/tags", "/api/ps"]


def test_discover_empty_inventory(monkeypatch):
    mock_discovery(monkeypatch, [], [])

    snapshot = OllamaRuntimeDiscovery().discover(
        total_memory_bytes=8589934592,
    )

    assert snapshot.installed_models == ()
    assert snapshot.loaded_models == ()
    assert snapshot.memory_free_percent is None


def test_discovery_includes_nonregistered_models(
    monkeypatch,
):
    payload = make_installed_payload(
        name="nomic-embed-text:latest",
        model="nomic-embed-text:latest",
    )

    mock_discovery(monkeypatch, [payload], [])

    snapshot = OllamaRuntimeDiscovery().discover(
        total_memory_bytes=8589934592,
    )

    assert snapshot.get_installed(
        "nomic-embed-text:latest"
    ) is not None


@pytest.mark.parametrize(
    "record",
    [
        None,
        {},
        make_installed_payload(name="different"),
        make_installed_payload(digest="invalid"),
        make_installed_payload(size=True),
        make_installed_payload(details=None),
        make_installed_payload(details={}),
        make_installed_payload(
            details={
                "quantization_level": "Q4_K_M",
                "context_length": 0,
            }
        ),
    ],
)
def test_discovery_rejects_invalid_installed_metadata(
    monkeypatch,
    record,
):
    mock_discovery(monkeypatch, [record], [])

    with pytest.raises(RuntimeDiscoveryError):
        OllamaRuntimeDiscovery().discover(
            total_memory_bytes=8589934592,
        )


@pytest.mark.parametrize(
    "record",
    [
        None,
        {},
        make_loaded_payload(name="different"),
        make_loaded_payload(digest="invalid"),
        make_loaded_payload(size_vram=-1),
        make_loaded_payload(context_length=None),
    ],
)
def test_discovery_rejects_invalid_loaded_metadata(
    monkeypatch,
    record,
):
    mock_discovery(monkeypatch, [], [record])

    with pytest.raises(RuntimeDiscoveryError):
        OllamaRuntimeDiscovery().discover(
            total_memory_bytes=8589934592,
        )


def test_discovery_rejects_duplicate_inventory(
    monkeypatch,
):
    record = make_installed_payload()

    mock_discovery(
        monkeypatch,
        [record, record],
        [],
    )

    with pytest.raises(RuntimeDiscoveryError):
        OllamaRuntimeDiscovery().discover(
            total_memory_bytes=8589934592,
        )


def test_invalid_system_measurements_prevent_discovery(
    monkeypatch,
):
    calls = mock_discovery(monkeypatch, [], [])

    with pytest.raises(ValueError):
        OllamaRuntimeDiscovery().discover(
            total_memory_bytes=0,
        )

    assert calls == []


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/generate",
        "/api/chat",
        "/api/pull",
        "/api/delete",
        "https://example.com",
    ],
)
def test_discovery_rejects_other_endpoints(endpoint):
    with pytest.raises(ValueError):
        OllamaRuntimeDiscovery()._fetch(endpoint)


@pytest.mark.parametrize(
    "endpoint",
    ["/api/tags", "/api/ps"],
)
def test_discovery_uses_metadata_get_request(
    monkeypatch,
    endpoint,
):
    import io
    import urllib.request

    calls = []

    def open_request(request, timeout):
        calls.append(
            (
                request.full_url,
                request.get_method(),
                timeout,
            )
        )

        return io.BytesIO(b'{"models": []}')

    from types import SimpleNamespace

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: SimpleNamespace(
            open=open_request
        ),
    )

    result = OllamaRuntimeDiscovery()._fetch(endpoint)

    assert result == {"models": []}
    assert calls == [
        (
            "http://localhost:11434" + endpoint,
            "GET",
            5,
        )
    ]


@pytest.mark.parametrize(
    "raw",
    [
        b"invalid json",
        b"[]",
        b"null",
        b"{}",
        b'{"models": null}',
        b'{"models": {}}',
        b"x" * 2_000_001,
    ],
)
def test_discovery_rejects_invalid_response(
    monkeypatch,
    raw,
):
    import io
    import urllib.request

    from types import SimpleNamespace

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: SimpleNamespace(
            open=lambda *args, **kwargs: io.BytesIO(raw)
        ),
    )

    with pytest.raises(RuntimeDiscoveryError):
        OllamaRuntimeDiscovery()._fetch("/api/tags")


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timeout"),
        ConnectionRefusedError("unavailable"),
    ],
)
def test_discovery_connection_failure(
    monkeypatch,
    error,
):
    import urllib.request

    def fail(*args, **kwargs):
        raise error

    from types import SimpleNamespace

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: SimpleNamespace(
            open=fail
        ),
    )

    with pytest.raises(RuntimeDiscoveryError):
        OllamaRuntimeDiscovery()._fetch("/api/tags")


from src.model_router import verify_model_identity


@pytest.mark.parametrize("model", list(MODEL_REGISTRY))
def test_registry_full_digest_consistency(model):
    capability = get_model_capability(model)

    assert len(capability.expected_digest) == 64

    assert capability.expected_digest.startswith(
        capability.digest_prefix
    )

    assert all(
        char in "0123456789abcdef"
        for char in capability.expected_digest
    )


@pytest.mark.parametrize("model", list(MODEL_REGISTRY))
def test_valid_installed_model_identity(model):
    capability = get_model_capability(model)

    installed = make_installed_model(
        model=model,
        digest=capability.expected_digest,
        quantization=capability.weight_quantization,
        supported_context=capability.supported_context,
    )

    snapshot = make_runtime_snapshot(
        installed_models=(installed,),
    )

    assert verify_model_identity(
        model,
        snapshot,
    ) is None


def test_unavailable_model_identity():
    snapshot = make_runtime_snapshot(
        installed_models=(),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.MODEL_UNAVAILABLE


def test_same_prefix_different_digest_rejected():
    digest = RUNTIME_TEST_DIGEST

    changed_digest = (
        digest[:-1]
        + ("0" if digest[-1] != "0" else "1")
    )

    assert changed_digest[:12] == digest[:12]
    assert changed_digest != digest

    snapshot = make_runtime_snapshot(
        installed_models=(
            make_installed_model(
                digest=changed_digest,
            ),
        ),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.MODEL_IDENTITY_MISMATCH


@pytest.mark.parametrize(
    "overrides",
    [
        {"digest": "a" * 64},
        {"quantization": "Q8_0"},
        {"quantization": "Q5_K_M"},
        {"supported_context": 4096},
        {"supported_context": 65536},
    ],
)
def test_installed_identity_mismatch(overrides):
    snapshot = make_runtime_snapshot(
        installed_models=(
            make_installed_model(**overrides),
        ),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.MODEL_IDENTITY_MISMATCH


def test_matching_loaded_model_identity():
    snapshot = make_runtime_snapshot(
        loaded_models=(make_loaded_model(),),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"digest": "b" * 64},
        {"context_length": 65536},
    ],
)
def test_loaded_model_identity_mismatch(overrides):
    snapshot = make_runtime_snapshot(
        loaded_models=(
            make_loaded_model(**overrides),
        ),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.MODEL_IDENTITY_MISMATCH


def test_loaded_model_without_installed_record():
    snapshot = make_runtime_snapshot(
        installed_models=(),
        loaded_models=(make_loaded_model(),),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.MODEL_UNAVAILABLE


def test_unrelated_loaded_model_does_not_change_identity():
    snapshot = make_runtime_snapshot(
        loaded_models=(
            make_loaded_model(
                model="unrelated-model",
                digest="c" * 64,
            ),
        ),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is None


@pytest.mark.parametrize(
    "model",
    [
        "unknown",
        "nomic-embed-text:latest",
        "qwen2.5:1.5b-instruct-q8_0",
        "qwen2.5:1.5b-instruct-q5_K_M",
    ],
)
def test_identity_rejects_unregistered_models(model):
    with pytest.raises(ValueError):
        verify_model_identity(
            model,
            make_runtime_snapshot(),
        )


@pytest.mark.parametrize(
    "snapshot",
    [None, {}, [], True],
)
def test_identity_rejects_invalid_snapshot(snapshot):
    with pytest.raises(TypeError):
        verify_model_identity(
            "qwen2.5:1.5b",
            snapshot,
        )


def test_identity_verification_requires_no_inference(
    monkeypatch,
):
    from src.llm_client import OllamaClient

    def forbidden(*args, **kwargs):
        pytest.fail(
            "Identity verification must not execute inference."
        )

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        forbidden,
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        make_runtime_snapshot(),
    ) is None


from src.model_router import verify_model_identity


@pytest.mark.parametrize("model", list(MODEL_REGISTRY))
def test_registry_full_digest_consistency(model):
    capability = get_model_capability(model)

    assert len(capability.expected_digest) == 64

    assert capability.expected_digest.startswith(
        capability.digest_prefix
    )

    assert all(
        char in "0123456789abcdef"
        for char in capability.expected_digest
    )


@pytest.mark.parametrize("model", list(MODEL_REGISTRY))
def test_valid_installed_model_identity(model):
    capability = get_model_capability(model)

    installed = make_installed_model(
        model=model,
        digest=capability.expected_digest,
        quantization=capability.weight_quantization,
        supported_context=capability.supported_context,
    )

    snapshot = make_runtime_snapshot(
        installed_models=(installed,),
    )

    assert verify_model_identity(
        model,
        snapshot,
    ) is None


def test_unavailable_model_identity():
    snapshot = make_runtime_snapshot(
        installed_models=(),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.MODEL_UNAVAILABLE


def test_same_prefix_different_digest_rejected():
    digest = RUNTIME_TEST_DIGEST

    changed_digest = (
        digest[:-1]
        + ("0" if digest[-1] != "0" else "1")
    )

    assert changed_digest[:12] == digest[:12]
    assert changed_digest != digest

    snapshot = make_runtime_snapshot(
        installed_models=(
            make_installed_model(
                digest=changed_digest,
            ),
        ),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.MODEL_IDENTITY_MISMATCH


@pytest.mark.parametrize(
    "overrides",
    [
        {"digest": "a" * 64},
        {"quantization": "Q8_0"},
        {"quantization": "Q5_K_M"},
        {"supported_context": 4096},
        {"supported_context": 65536},
    ],
)
def test_installed_identity_mismatch(overrides):
    snapshot = make_runtime_snapshot(
        installed_models=(
            make_installed_model(**overrides),
        ),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.MODEL_IDENTITY_MISMATCH


def test_matching_loaded_model_identity():
    snapshot = make_runtime_snapshot(
        loaded_models=(make_loaded_model(),),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"digest": "b" * 64},
        {"context_length": 65536},
    ],
)
def test_loaded_model_identity_mismatch(overrides):
    snapshot = make_runtime_snapshot(
        loaded_models=(
            make_loaded_model(**overrides),
        ),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.MODEL_IDENTITY_MISMATCH


def test_loaded_model_without_installed_record():
    snapshot = make_runtime_snapshot(
        installed_models=(),
        loaded_models=(make_loaded_model(),),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.MODEL_UNAVAILABLE


def test_unrelated_loaded_model_does_not_change_identity():
    snapshot = make_runtime_snapshot(
        loaded_models=(
            make_loaded_model(
                model="unrelated-model",
                digest="c" * 64,
            ),
        ),
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        snapshot,
    ) is None


@pytest.mark.parametrize(
    "model",
    [
        "unknown",
        "nomic-embed-text:latest",
        "qwen2.5:1.5b-instruct-q8_0",
        "qwen2.5:1.5b-instruct-q5_K_M",
    ],
)
def test_identity_rejects_unregistered_models(model):
    with pytest.raises(ValueError):
        verify_model_identity(
            model,
            make_runtime_snapshot(),
        )


@pytest.mark.parametrize(
    "snapshot",
    [None, {}, [], True],
)
def test_identity_rejects_invalid_snapshot(snapshot):
    with pytest.raises(TypeError):
        verify_model_identity(
            "qwen2.5:1.5b",
            snapshot,
        )


def test_identity_verification_requires_no_inference(
    monkeypatch,
):
    from src.llm_client import OllamaClient

    def forbidden(*args, **kwargs):
        pytest.fail(
            "Identity verification must not execute inference."
        )

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        forbidden,
    )

    assert verify_model_identity(
        "qwen2.5:1.5b",
        make_runtime_snapshot(),
    ) is None


from src.model_router import (
    ResourcePolicy,
    verify_resource_eligibility,
    ALLOWED_EMBEDDING_MODEL,
    EXPECTED_EMBEDDING_DIGEST,
)


def test_default_resource_policy():
    policy = ResourcePolicy()

    assert policy.minimum_total_memory_bytes == 8589934592
    assert policy.minimum_memory_free_percent == 25


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"minimum_total_memory_bytes": 0}, ValueError),
        ({"minimum_total_memory_bytes": -1}, ValueError),
        ({"minimum_total_memory_bytes": True}, TypeError),
        ({"minimum_total_memory_bytes": 8.5}, TypeError),
        ({"minimum_memory_free_percent": 0}, ValueError),
        ({"minimum_memory_free_percent": -1}, ValueError),
        ({"minimum_memory_free_percent": 101}, ValueError),
        ({"minimum_memory_free_percent": True}, TypeError),
        ({"minimum_memory_free_percent": 25.5}, TypeError),
    ],
)
def test_invalid_resource_policy(overrides, error):
    with pytest.raises(error):
        ResourcePolicy(**overrides)


def test_resource_policy_is_immutable():
    policy = ResourcePolicy()

    with pytest.raises(FrozenInstanceError):
        policy.minimum_memory_free_percent = 10


@pytest.mark.parametrize("model", list(MODEL_REGISTRY))
def test_resource_eligible_without_loaded_models(model):
    assert verify_resource_eligibility(
        model,
        make_runtime_snapshot(),
    ) is None


@pytest.mark.parametrize(
    "percent,expected",
    [
        (None, RoutingReason.RESOURCE_CONSTRAINT),
        (0, RoutingReason.RESOURCE_CONSTRAINT),
        (10, RoutingReason.RESOURCE_CONSTRAINT),
        (24, RoutingReason.RESOURCE_CONSTRAINT),
        (25, None),
        (26, None),
        (67, None),
        (100, None),
    ],
)
def test_memory_pressure_boundaries(percent, expected):
    snapshot = make_runtime_snapshot(
        memory_free_percent=percent,
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        snapshot,
    ) is expected


@pytest.mark.parametrize(
    "memory,expected",
    [
        (4 * 1024**3, RoutingReason.RESOURCE_CONSTRAINT),
        (8 * 1024**3 - 1, RoutingReason.RESOURCE_CONSTRAINT),
        (8 * 1024**3, None),
        (16 * 1024**3, None),
    ],
)
def test_physical_memory_boundaries(memory, expected):
    snapshot = make_runtime_snapshot(
        total_memory_bytes=memory,
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        snapshot,
    ) is expected


def test_custom_resource_policy():
    policy = ResourcePolicy(
        minimum_memory_free_percent=40,
    )

    snapshot = make_runtime_snapshot(
        memory_free_percent=39,
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        snapshot,
        policy,
    ) is RoutingReason.RESOURCE_CONSTRAINT


def test_selected_model_already_resident():
    snapshot = make_runtime_snapshot(
        loaded_models=(make_loaded_model(),),
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        snapshot,
    ) is None


def test_different_generation_model_resident():
    snapshot = make_runtime_snapshot(
        loaded_models=(make_loaded_model(),),
    )

    assert verify_resource_eligibility(
        "qwen2.5:3b",
        snapshot,
    ) is RoutingReason.RESOURCE_CONSTRAINT


def test_multiple_generation_models_rejected():
    other = make_loaded_model(
        model="qwen2.5:3b",
        digest=get_model_capability(
            "qwen2.5:3b"
        ).expected_digest,
    )

    snapshot = make_runtime_snapshot(
        loaded_models=(
            make_loaded_model(),
            other,
        ),
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.RESOURCE_CONSTRAINT


def test_unknown_resident_model_rejected():
    unknown = make_loaded_model(
        model="unknown-model",
        digest="a" * 64,
    )

    snapshot = make_runtime_snapshot(
        loaded_models=(unknown,),
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.RESOURCE_CONSTRAINT


def make_embedding_installed(**overrides):
    values = {
        "model": ALLOWED_EMBEDDING_MODEL,
        "digest": EXPECTED_EMBEDDING_DIGEST,
        "size_bytes": 274302450,
        "quantization": "F16",
        "supported_context": 2048,
    }

    values.update(overrides)

    return make_installed_model(**values)


def make_embedding_loaded(**overrides):
    values = {
        "model": ALLOWED_EMBEDDING_MODEL,
        "digest": EXPECTED_EMBEDDING_DIGEST,
        "size_bytes": 400000000,
        "size_vram_bytes": 300000000,
        "context_length": 2048,
    }

    values.update(overrides)

    return make_loaded_model(**values)


def test_known_embedding_model_allowed():
    snapshot = make_runtime_snapshot(
        installed_models=(
            make_installed_model(),
            make_embedding_installed(),
        ),
        loaded_models=(make_embedding_loaded(),),
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        snapshot,
    ) is None


def test_selected_model_and_embedding_allowed():
    snapshot = make_runtime_snapshot(
        installed_models=(
            make_installed_model(),
            make_embedding_installed(),
        ),
        loaded_models=(
            make_loaded_model(),
            make_embedding_loaded(),
        ),
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        snapshot,
    ) is None


@pytest.mark.parametrize(
    "installed,loaded",
    [
        (
            (),
            make_embedding_loaded(),
        ),
        (
            (make_embedding_installed(digest="a" * 64),),
            make_embedding_loaded(),
        ),
        (
            (make_embedding_installed(),),
            make_embedding_loaded(digest="b" * 64),
        ),
    ],
)
def test_embedding_identity_mismatch(installed, loaded):
    snapshot = make_runtime_snapshot(
        installed_models=installed,
        loaded_models=(loaded,),
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        snapshot,
    ) is RoutingReason.MODEL_IDENTITY_MISMATCH


@pytest.mark.parametrize("policy", [None, {}, True])
def test_resource_check_rejects_invalid_policy(policy):
    with pytest.raises(TypeError):
        verify_resource_eligibility(
            "qwen2.5:1.5b",
            make_runtime_snapshot(),
            policy,
        )


@pytest.mark.parametrize("snapshot", [None, {}, True])
def test_resource_check_rejects_invalid_snapshot(snapshot):
    with pytest.raises(TypeError):
        verify_resource_eligibility(
            "qwen2.5:1.5b",
            snapshot,
        )


def test_resource_check_rejects_unregistered_candidate():
    with pytest.raises(ValueError):
        verify_resource_eligibility(
            "unknown-model",
            make_runtime_snapshot(),
        )


def test_resource_check_requires_no_inference(monkeypatch):
    from src.llm_client import OllamaClient

    def forbidden(*args, **kwargs):
        pytest.fail("Resource checks must not execute inference.")

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        forbidden,
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        make_runtime_snapshot(),
    ) is None


def make_combined_snapshot(**overrides):
    installed = tuple(
        make_installed_model(
            model=name,
            digest=capability.expected_digest,
            quantization=capability.weight_quantization,
            supported_context=capability.supported_context,
        )
        for name, capability in MODEL_REGISTRY.items()
    )

    values = {
        "installed_models": installed,
        "loaded_models": (),
        "total_memory_bytes": 8589934592,
        "memory_free_percent": 65,
    }

    values.update(overrides)

    return RuntimeSnapshot(**values)


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize("agent", list(AgentType))
def test_combined_eligible_selection(mode, agent):
    router = ModelRouter(
        policy=RoutingPolicy(mode=mode)
    )

    request = RoutingRequest(agent=agent)

    decision = router.select_eligible(
        request,
        "Database connection timeout.",
        make_combined_snapshot(),
    )

    assert decision == router.select(request)
    assert decision.status is RoutingStatus.SELECTED
    assert decision.production_approved is False


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize("agent", list(AgentType))
def test_combined_context_rejection(mode, agent):
    router = ModelRouter(
        policy=RoutingPolicy(mode=mode)
    )

    decision = router.select_eligible(
        RoutingRequest(agent=agent),
        "x" * 7000,
        make_combined_snapshot(),
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.selected_model is None
    assert decision.reason is (
        RoutingReason.CONTEXT_BUDGET_EXCEEDED
    )


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize("agent", list(AgentType))
def test_combined_unavailable_model(mode, agent):
    router = ModelRouter(
        policy=RoutingPolicy(mode=mode)
    )

    decision = router.select_eligible(
        RoutingRequest(agent=agent),
        "Database timeout.",
        make_combined_snapshot(installed_models=()),
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.selected_model is None
    assert decision.reason is RoutingReason.MODEL_UNAVAILABLE


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize("agent", list(AgentType))
def test_combined_identity_mismatch(mode, agent):
    router = ModelRouter(
        policy=RoutingPolicy(mode=mode)
    )

    request = RoutingRequest(agent=agent)
    selected = router.select(request).selected_model

    snapshot = make_combined_snapshot(
        installed_models=(
            make_installed_model(
                model=selected,
                digest="a" * 64,
            ),
        ),
    )

    decision = router.select_eligible(
        request,
        "Database timeout.",
        snapshot,
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.selected_model is None
    assert decision.reason is (
        RoutingReason.MODEL_IDENTITY_MISMATCH
    )


@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize("agent", list(AgentType))
def test_combined_resource_rejection(mode, agent):
    router = ModelRouter(
        policy=RoutingPolicy(mode=mode)
    )

    decision = router.select_eligible(
        RoutingRequest(agent=agent),
        "Database timeout.",
        make_combined_snapshot(memory_free_percent=10),
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.selected_model is None
    assert decision.reason is RoutingReason.RESOURCE_CONSTRAINT


def test_combined_missing_memory_information():
    decision = ModelRouter().select_eligible(
        RoutingRequest(agent=AgentType.EVIDENCE),
        "Database timeout.",
        make_combined_snapshot(memory_free_percent=None),
    )

    assert decision.reason is RoutingReason.RESOURCE_CONSTRAINT


def test_combined_custom_resource_policy():
    decision = ModelRouter().select_eligible(
        RoutingRequest(agent=AgentType.EVIDENCE),
        "Database timeout.",
        make_combined_snapshot(),
        resource_policy=ResourcePolicy(
            minimum_memory_free_percent=70,
        ),
    )

    assert decision.reason is RoutingReason.RESOURCE_CONSTRAINT


def test_combined_custom_context_configuration():
    decision = ModelRouter().select_eligible(
        RoutingRequest(agent=AgentType.EVIDENCE),
        "x" * 7000,
        make_combined_snapshot(),
        num_ctx=8192,
        num_predict=256,
    )

    assert decision.status is RoutingStatus.SELECTED


def test_combined_rejects_other_resident_generation_model():
    decision = ModelRouter().select_eligible(
        RoutingRequest(agent=AgentType.EVIDENCE),
        "Database timeout.",
        make_combined_snapshot(
            loaded_models=(make_loaded_model(),),
        ),
    )

    assert decision.reason is RoutingReason.RESOURCE_CONSTRAINT


def test_combined_allows_selected_resident_model():
    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        )
    )

    decision = router.select_eligible(
        RoutingRequest(agent=AgentType.DIAGNOSIS),
        "Database timeout.",
        make_combined_snapshot(
            loaded_models=(make_loaded_model(),),
        ),
    )

    assert decision.status is RoutingStatus.SELECTED
    assert decision.selected_model == "qwen2.5:1.5b"


def test_combined_allows_verified_embedding_model():
    snapshot = make_combined_snapshot()

    snapshot = make_combined_snapshot(
        installed_models=(
            *snapshot.installed_models,
            make_embedding_installed(),
        ),
        loaded_models=(make_embedding_loaded(),),
    )

    decision = ModelRouter().select_eligible(
        RoutingRequest(agent=AgentType.EVIDENCE),
        "Database timeout.",
        snapshot,
    )

    assert decision.status is RoutingStatus.SELECTED


def test_combined_context_failure_short_circuits(
    monkeypatch,
):
    import src.model_router as module

    def forbidden(*args, **kwargs):
        pytest.fail("Later checks must not execute.")

    monkeypatch.setattr(
        module,
        "verify_model_identity",
        forbidden,
    )

    monkeypatch.setattr(
        module,
        "verify_resource_eligibility",
        forbidden,
    )

    decision = ModelRouter().select_eligible(
        RoutingRequest(agent=AgentType.EVIDENCE),
        "x" * 7000,
        make_combined_snapshot(),
    )

    assert decision.reason is (
        RoutingReason.CONTEXT_BUDGET_EXCEEDED
    )


def test_combined_identity_failure_short_circuits(
    monkeypatch,
):
    import src.model_router as module

    def forbidden(*args, **kwargs):
        pytest.fail("Resource check must not execute.")

    monkeypatch.setattr(
        module,
        "verify_resource_eligibility",
        forbidden,
    )

    decision = ModelRouter().select_eligible(
        RoutingRequest(agent=AgentType.EVIDENCE),
        "Database timeout.",
        make_combined_snapshot(installed_models=()),
    )

    assert decision.reason is RoutingReason.MODEL_UNAVAILABLE


def test_combined_does_not_fallback():
    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        )
    )

    snapshot = make_combined_snapshot()

    alternative = snapshot.get_installed(
        "qwen2.5:3b"
    )

    decision = router.select_eligible(
        RoutingRequest(agent=AgentType.DIAGNOSIS),
        "Database timeout.",
        make_combined_snapshot(
            installed_models=(alternative,),
        ),
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.selected_model is None
    assert decision.reason is RoutingReason.MODEL_UNAVAILABLE


def test_combined_preserves_missing_preference(monkeypatch):
    import src.model_router as module

    monkeypatch.setattr(
        module,
        "AGENT_MODEL_PREFERENCES",
        {},
    )

    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        )
    )

    decision = router.select_eligible(
        RoutingRequest(agent=AgentType.DIAGNOSIS),
        "Database timeout.",
        make_combined_snapshot(),
    )

    assert decision.reason is RoutingReason.NO_ELIGIBLE_MODEL


@pytest.mark.parametrize("snapshot", [None, {}, True])
def test_combined_rejects_invalid_snapshot(snapshot):
    with pytest.raises(TypeError):
        ModelRouter().select_eligible(
            RoutingRequest(agent=AgentType.EVIDENCE),
            "Database timeout.",
            snapshot,
        )


@pytest.mark.parametrize("policy", [{}, True, "policy"])
def test_combined_rejects_invalid_resource_policy(policy):
    with pytest.raises(TypeError):
        ModelRouter().select_eligible(
            RoutingRequest(agent=AgentType.EVIDENCE),
            "Database timeout.",
            make_combined_snapshot(),
            resource_policy=policy,
        )


def test_combined_selection_is_deterministic():
    router = ModelRouter()
    request = RoutingRequest(agent=AgentType.EVIDENCE)
    snapshot = make_combined_snapshot()

    reference = router.select_eligible(
        request,
        "Database timeout.",
        snapshot,
    )

    for _ in range(10):
        assert router.select_eligible(
            request,
            "Database timeout.",
            snapshot,
        ) == reference


def test_combined_requires_no_inference_or_discovery(
    monkeypatch,
):
    from src.llm_client import OllamaClient

    def forbidden(*args, **kwargs):
        pytest.fail("Eligibility must not perform network I/O.")

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaRuntimeDiscovery,
        "_fetch",
        forbidden,
    )

    decision = ModelRouter().select_eligible(
        RoutingRequest(agent=AgentType.EVIDENCE),
        "Database timeout.",
        make_combined_snapshot(),
    )

    assert decision.status is RoutingStatus.SELECTED


@pytest.mark.parametrize(
    "raw",
    [
        b'{"models": [], "models": []}',
        b'{"models": [{"size": 1, "size": 2}]}',
        b'{"models": [], "value": NaN}',
        b'{"models": [], "value": Infinity}',
        b'{"models": [], "value": -Infinity}',
    ],
)
def test_strict_discovery_json(monkeypatch, raw):
    import io
    import urllib.request
    from types import SimpleNamespace

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: SimpleNamespace(
            open=lambda *args, **kwargs: io.BytesIO(raw)
        ),
    )

    with pytest.raises(RuntimeDiscoveryError):
        OllamaRuntimeDiscovery()._fetch("/api/tags")


def test_discovery_disables_environment_proxies(
    monkeypatch,
):
    import io
    import urllib.request
    from types import SimpleNamespace

    captured = []

    def build(*handlers):
        captured.extend(handlers)

        return SimpleNamespace(
            open=lambda *args, **kwargs: io.BytesIO(
                b'{"models": []}'
            )
        )

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        build,
    )

    OllamaRuntimeDiscovery()._fetch("/api/tags")

    proxy = next(
        handler for handler in captured
        if isinstance(
            handler,
            urllib.request.ProxyHandler,
        )
    )

    assert proxy.proxies == {}


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_discovery_blocks_redirects(monkeypatch, code):
    import urllib.request
    from types import SimpleNamespace

    def build(*handlers):
        redirect = next(
            handler for handler in handlers
            if isinstance(
                handler,
                urllib.request.HTTPRedirectHandler,
            )
        )

        def open_request(request, timeout):
            return redirect.redirect_request(
                request,
                None,
                code,
                "Redirect",
                {},
                "http://example.invalid/metadata",
            )

        return SimpleNamespace(open=open_request)

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        build,
    )

    with pytest.raises(
        RuntimeDiscoveryError,
        match="redirects are prohibited",
    ):
        OllamaRuntimeDiscovery()._fetch("/api/tags")


@pytest.mark.parametrize(
    "timestamp,error",
    [
        (None, TypeError),
        (True, TypeError),
        ("100", TypeError),
        (-1, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
    ],
)
def test_invalid_snapshot_timestamp(timestamp, error):
    with pytest.raises(error):
        make_runtime_snapshot(
            captured_at=timestamp,
        )


@pytest.mark.parametrize(
    "age,expected",
    [
        (0, None),
        (4, None),
        (5, None),
        (5.001, RoutingReason.RESOURCE_CONSTRAINT),
        (60, RoutingReason.RESOURCE_CONSTRAINT),
        (-1, RoutingReason.RESOURCE_CONSTRAINT),
    ],
)
def test_snapshot_freshness_boundaries(
    monkeypatch,
    age,
    expected,
):
    import src.model_router as module

    snapshot = make_runtime_snapshot(
        captured_at=100.0,
    )

    monkeypatch.setattr(
        module.time,
        "monotonic",
        lambda: 100.0 + age,
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        snapshot,
    ) is expected


@pytest.mark.parametrize(
    "value,error",
    [
        (0, ValueError),
        (-1, ValueError),
        (True, TypeError),
        (1.5, TypeError),
    ],
)
def test_invalid_snapshot_age_policy(value, error):
    with pytest.raises(error):
        ResourcePolicy(
            maximum_snapshot_age_seconds=value,
        )


def test_custom_snapshot_age_policy(monkeypatch):
    import src.model_router as module

    snapshot = make_runtime_snapshot(
        captured_at=100.0,
    )

    monkeypatch.setattr(
        module.time,
        "monotonic",
        lambda: 108.0,
    )

    assert verify_resource_eligibility(
        "qwen2.5:1.5b",
        snapshot,
        ResourcePolicy(
            maximum_snapshot_age_seconds=10,
        ),
    ) is None


def test_discovery_timestamp_precedes_metadata_requests(
    monkeypatch,
):
    import src.model_router as module

    events = []

    def clock():
        events.append("timestamp")
        return 100.0

    def fetch(self, endpoint):
        events.append(endpoint)
        return {"models": []}

    monkeypatch.setattr(
        module.time,
        "monotonic",
        clock,
    )

    monkeypatch.setattr(
        OllamaRuntimeDiscovery,
        "_fetch",
        fetch,
    )

    snapshot = OllamaRuntimeDiscovery().discover(
        total_memory_bytes=8589934592,
        memory_free_percent=65,
    )

    assert snapshot.captured_at == 100.0

    assert events[-3:] == [
        "timestamp",
        "/api/tags",
        "/api/ps",
    ]


def test_combined_rejects_stale_snapshot(monkeypatch):
    import src.model_router as module

    snapshot = make_combined_snapshot(
        captured_at=100.0,
    )

    monkeypatch.setattr(
        module.time,
        "monotonic",
        lambda: 106.0,
    )

    decision = ModelRouter().select_eligible(
        RoutingRequest(agent=AgentType.EVIDENCE),
        "Database timeout.",
        snapshot,
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.selected_model is None
    assert decision.reason is RoutingReason.RESOURCE_CONSTRAINT


from src.model_router import MacOSRuntimeSnapshotProvider


def mock_macos_resources(
    monkeypatch,
    total="8589934592",
    pressure="System-wide memory free percentage: 65%",
):
    import platform
    import subprocess

    monkeypatch.setattr(
        platform,
        "system",
        lambda: "Darwin",
    )

    def fake_command(command, **kwargs):
        assert kwargs["timeout"] == 5
        assert kwargs["text"] is True

        if command[0] == "/usr/sbin/sysctl":
            return total

        if command[0] == "/usr/bin/memory_pressure":
            return pressure

        pytest.fail("Unexpected system command.")

    monkeypatch.setattr(
        subprocess,
        "check_output",
        fake_command,
    )


def test_macos_provider_collects_runtime_metadata(monkeypatch):
    mock_macos_resources(monkeypatch)

    calls = []

    def discover(self, **kwargs):
        calls.append(kwargs)
        return make_runtime_snapshot(**kwargs)

    monkeypatch.setattr(
        OllamaRuntimeDiscovery,
        "discover",
        discover,
    )

    snapshot = MacOSRuntimeSnapshotProvider()()

    assert snapshot.total_memory_bytes == 8589934592
    assert snapshot.memory_free_percent == 65
    assert len(calls) == 1


@pytest.mark.parametrize(
    "pressure",
    [
        "",
        "Unavailable",
        "System-wide memory free percentage: 101%",
        "System-wide memory free percentage: -1%",
        "System-wide memory free percentage: 65.5%",
        (
            "System-wide memory free percentage: 65%\n"
            "System-wide memory free percentage: 70%"
        ),
    ],
)
def test_macos_provider_rejects_invalid_pressure(
    monkeypatch,
    pressure,
):
    mock_macos_resources(
        monkeypatch,
        pressure=pressure,
    )

    with pytest.raises(RuntimeDiscoveryError):
        MacOSRuntimeSnapshotProvider()()


@pytest.mark.parametrize(
    "total",
    ["0", "-1", "unknown", ""],
)
def test_macos_provider_rejects_invalid_total_memory(
    monkeypatch,
    total,
):
    mock_macos_resources(
        monkeypatch,
        total=total,
    )

    with pytest.raises(RuntimeDiscoveryError):
        MacOSRuntimeSnapshotProvider()()


@pytest.mark.parametrize(
    "system",
    ["Linux", "Windows"],
)
def test_macos_provider_rejects_unsupported_platform(
    monkeypatch,
    system,
):
    import platform

    monkeypatch.setattr(
        platform,
        "system",
        lambda: system,
    )

    with pytest.raises(
        RuntimeDiscoveryError,
        match="requires Darwin",
    ):
        MacOSRuntimeSnapshotProvider()()


@pytest.mark.parametrize(
    "failure",
    ["missing", "timeout", "command"],
)
def test_macos_provider_handles_command_failure(
    monkeypatch,
    failure,
):
    import subprocess

    mock_macos_resources(monkeypatch)

    def fail(*args, **kwargs):
        if failure == "missing":
            raise FileNotFoundError()

        if failure == "timeout":
            raise subprocess.TimeoutExpired("command", 5)

        raise subprocess.CalledProcessError(1, "command")

    monkeypatch.setattr(
        subprocess,
        "check_output",
        fail,
    )

    with pytest.raises(RuntimeDiscoveryError):
        MacOSRuntimeSnapshotProvider()()


def test_macos_provider_propagates_discovery_failure(
    monkeypatch,
):
    mock_macos_resources(monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeDiscoveryError("Discovery unavailable.")

    monkeypatch.setattr(
        OllamaRuntimeDiscovery,
        "discover",
        fail,
    )

    with pytest.raises(
        RuntimeDiscoveryError,
        match="Discovery unavailable",
    ):
        MacOSRuntimeSnapshotProvider()()


def test_macos_provider_timestamp_precedes_measurement(
    monkeypatch,
):
    import time

    mock_macos_resources(monkeypatch)

    discovery_times = []

    def discover(self, **kwargs):
        discovery_times.append(time.monotonic())
        return make_runtime_snapshot(**kwargs)

    monkeypatch.setattr(
        OllamaRuntimeDiscovery,
        "discover",
        discover,
    )

    before = time.monotonic()
    snapshot = MacOSRuntimeSnapshotProvider()()

    assert before <= snapshot.captured_at
    assert snapshot.captured_at <= discovery_times[0]


def test_macos_provider_rejects_invalid_discovery():
    with pytest.raises(TypeError):
        MacOSRuntimeSnapshotProvider(discovery=None)


def test_macos_provider_initialization_is_lazy(monkeypatch):
    import subprocess

    def forbidden(*args, **kwargs):
        pytest.fail("Provider initialization performed I/O.")

    monkeypatch.setattr(
        subprocess,
        "check_output",
        forbidden,
    )

    monkeypatch.setattr(
        OllamaRuntimeDiscovery,
        "discover",
        forbidden,
    )

    provider = MacOSRuntimeSnapshotProvider()

    assert callable(provider)

# ============================================================
# Structured resource failure classification
# ============================================================

from dataclasses import replace as resource_replace
import time as resource_time

from src.model_router import (
    ResourceFailureReason,
    classify_resource_failure,
)


def make_classification_snapshot(
    *,
    memory_free=65,
    total_memory=8 * 1024**3,
    loaded_models=(),
    installed_models=None,
    captured_at=None,
):
    from src.model_router import (
        RuntimeSnapshot,
        InstalledModel,
        get_model_capability,
        list_registered_models,
    )

    if installed_models is None:
        installed_models = tuple(
            InstalledModel(
                model=model,
                digest=get_model_capability(model).expected_digest,
                size_bytes=(
                    get_model_capability(model).storage_mb * 1_000_000
                ),
                quantization=(
                    get_model_capability(model).weight_quantization
                ),
                supported_context=(
                    get_model_capability(model).supported_context
                ),
            )
            for model in list_registered_models()
        )

    return RuntimeSnapshot(
        installed_models=installed_models,
        loaded_models=loaded_models,
        total_memory_bytes=total_memory,
        memory_free_percent=memory_free,
        captured_at=(
            resource_time.monotonic()
            if captured_at is None
            else captured_at
        ),
    )


def make_classification_loaded_model(model):
    from src.model_router import (
        LoadedModel,
        get_model_capability,
    )

    capability = get_model_capability(model)
    size = capability.storage_mb * 1_000_000

    return LoadedModel(
        model=model,
        digest=capability.expected_digest,
        size_bytes=size,
        size_vram_bytes=size,
        context_length=8192,
    )


@pytest.mark.parametrize(
    "model",
    ["qwen2.5:1.5b", "qwen2.5:3b"],
)
def test_classification_eligible_without_resident_models(model):
    snapshot = make_classification_snapshot()

    assert classify_resource_failure(model, snapshot) is None


@pytest.mark.parametrize(
    "model",
    ["qwen2.5:1.5b", "qwen2.5:3b"],
)
def test_classification_selected_model_resident(model):
    snapshot = make_classification_snapshot(
        loaded_models=(
            make_classification_loaded_model(model),
        ),
    )

    assert classify_resource_failure(model, snapshot) is None


@pytest.mark.parametrize(
    "overrides, expected",
    [
        (
            {"memory_free": None},
            ResourceFailureReason.MEMORY_INFORMATION_UNAVAILABLE,
        ),
        (
            {"memory_free": 24},
            ResourceFailureReason.INSUFFICIENT_FREE_MEMORY,
        ),
        (
            {"memory_free": 0},
            ResourceFailureReason.INSUFFICIENT_FREE_MEMORY,
        ),
        (
            {"total_memory": 4 * 1024**3},
            ResourceFailureReason.INSUFFICIENT_TOTAL_MEMORY,
        ),
    ],
)
def test_classification_memory_failures(overrides, expected):
    snapshot = make_classification_snapshot(**overrides)

    assert classify_resource_failure(
        "qwen2.5:3b", snapshot
    ) is expected


@pytest.mark.parametrize("memory_free", [25, 26, 100])
def test_classification_memory_boundary(memory_free):
    snapshot = make_classification_snapshot(
        memory_free=memory_free,
    )

    assert classify_resource_failure(
        "qwen2.5:3b", snapshot
    ) is None


@pytest.mark.parametrize(
    "offset, expected",
    [
        (-10, ResourceFailureReason.STALE_SNAPSHOT),
        (10, ResourceFailureReason.FUTURE_SNAPSHOT),
    ],
)
def test_classification_snapshot_age(offset, expected):
    snapshot = make_classification_snapshot(
        captured_at=resource_time.monotonic() + offset,
    )

    assert classify_resource_failure(
        "qwen2.5:3b", snapshot
    ) is expected


@pytest.mark.parametrize(
    "candidate, resident",
    [
        ("qwen2.5:1.5b", "qwen2.5:3b"),
        ("qwen2.5:3b", "qwen2.5:1.5b"),
    ],
)
def test_classification_incompatible_resident(candidate, resident):
    snapshot = make_classification_snapshot(
        loaded_models=(
            make_classification_loaded_model(resident),
        ),
    )

    assert classify_resource_failure(
        candidate, snapshot
    ) is ResourceFailureReason.INCOMPATIBLE_RESIDENT_MODEL


def test_classification_unknown_resident():
    loaded = resource_replace(
        make_classification_loaded_model("qwen2.5:3b"),
        model="unknown-model:latest",
    )

    snapshot = make_classification_snapshot(
        loaded_models=(loaded,),
    )

    assert classify_resource_failure(
        "qwen2.5:1.5b", snapshot
    ) is ResourceFailureReason.UNKNOWN_RESIDENT_MODEL


def test_classification_resident_digest_mismatch():
    loaded = resource_replace(
        make_classification_loaded_model("qwen2.5:3b"),
        digest="0" * 64,
    )

    snapshot = make_classification_snapshot(
        loaded_models=(loaded,),
    )

    assert classify_resource_failure(
        "qwen2.5:1.5b", snapshot
    ) is ResourceFailureReason.RESIDENT_MODEL_IDENTITY_MISMATCH


def test_classification_resident_not_installed():
    snapshot = make_classification_snapshot()

    snapshot = resource_replace(
        snapshot,
        installed_models=tuple(
            item for item in snapshot.installed_models
            if item.model != "qwen2.5:3b"
        ),
        loaded_models=(
            make_classification_loaded_model("qwen2.5:3b"),
        ),
    )

    assert classify_resource_failure(
        "qwen2.5:1.5b", snapshot
    ) is ResourceFailureReason.RESIDENT_MODEL_IDENTITY_MISMATCH


@pytest.mark.parametrize("reverse_order", [False, True])
def test_classification_unknown_resident_not_hidden(reverse_order):
    known = make_classification_loaded_model("qwen2.5:3b")

    unknown = resource_replace(
        known,
        model="unknown-model:latest",
    )

    residents = (known, unknown)

    if reverse_order:
        residents = tuple(reversed(residents))

    snapshot = make_classification_snapshot(
        loaded_models=residents,
    )

    assert classify_resource_failure(
        "qwen2.5:1.5b", snapshot
    ) is ResourceFailureReason.UNKNOWN_RESIDENT_MODEL


def test_classification_low_memory_blocks_incompatible_resident():
    snapshot = make_classification_snapshot(
        memory_free=24,
        loaded_models=(
            make_classification_loaded_model("qwen2.5:3b"),
        ),
    )

    assert classify_resource_failure(
        "qwen2.5:1.5b", snapshot
    ) is ResourceFailureReason.INSUFFICIENT_FREE_MEMORY


def test_classification_stale_snapshot_blocks_incompatible_resident():
    snapshot = make_classification_snapshot(
        captured_at=resource_time.monotonic() - 10,
        loaded_models=(
            make_classification_loaded_model("qwen2.5:3b"),
        ),
    )

    assert classify_resource_failure(
        "qwen2.5:1.5b", snapshot
    ) is ResourceFailureReason.STALE_SNAPSHOT


@pytest.mark.parametrize("reverse_order", [False, True])
def test_classification_embedding_failure_not_hidden(reverse_order):
    from src.model_router import ALLOWED_EMBEDDING_MODEL

    known = make_classification_loaded_model("qwen2.5:3b")

    embedding = resource_replace(
        known,
        model=ALLOWED_EMBEDDING_MODEL,
    )

    residents = (known, embedding)

    if reverse_order:
        residents = tuple(reversed(residents))

    snapshot = make_classification_snapshot(
        loaded_models=residents,
    )

    assert classify_resource_failure(
        "qwen2.5:1.5b", snapshot
    ) is ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH

# ============================================================
# Structured routing decision metadata
# ============================================================

@pytest.mark.parametrize(
    "failure",
    list(ResourceFailureReason),
)
def test_admission_metadata_valid_resource_decision(failure):
    reason = (
        RoutingReason.MODEL_IDENTITY_MISMATCH
        if failure
        is ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH
        else RoutingReason.RESOURCE_CONSTRAINT
    )

    decision = RoutingDecision(
        agent=AgentType.DIAGNOSIS,
        mode=RoutingMode.EXPERIMENTAL,
        status=RoutingStatus.REJECTED,
        selected_model=None,
        reason=reason,
        resource_failure=failure,
    )

    assert decision.resource_failure is failure
    assert decision.reason is reason
    assert decision.production_approved is False


def test_admission_metadata_selected_decision_rejected():
    with pytest.raises(ValueError):
        RoutingDecision(
            agent=AgentType.DIAGNOSIS,
            mode=RoutingMode.EXPERIMENTAL,
            status=RoutingStatus.SELECTED,
            selected_model="qwen2.5:1.5b",
            reason=RoutingReason.AGENT_PREFERENCE,
            resource_failure=(
                ResourceFailureReason.INCOMPATIBLE_RESIDENT_MODEL
            ),
        )


@pytest.mark.parametrize(
    "failure",
    ["incompatible_resident_model", 123, True, {}],
)
def test_admission_metadata_invalid_failure_type(failure):
    with pytest.raises(TypeError):
        RoutingDecision(
            agent=AgentType.DIAGNOSIS,
            mode=RoutingMode.EXPERIMENTAL,
            status=RoutingStatus.REJECTED,
            selected_model=None,
            reason=RoutingReason.RESOURCE_CONSTRAINT,
            resource_failure=failure,
        )


@pytest.mark.parametrize(
    "reason, failure",
    [
        (
            RoutingReason.RESOURCE_CONSTRAINT,
            ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH,
        ),
        (
            RoutingReason.MODEL_IDENTITY_MISMATCH,
            ResourceFailureReason.INCOMPATIBLE_RESIDENT_MODEL,
        ),
        (
            RoutingReason.MODEL_UNAVAILABLE,
            ResourceFailureReason.INSUFFICIENT_FREE_MEMORY,
        ),
        (
            RoutingReason.CONTEXT_BUDGET_EXCEEDED,
            ResourceFailureReason.STALE_SNAPSHOT,
        ),
    ],
)
def test_admission_metadata_incompatible_reason(reason, failure):
    with pytest.raises(ValueError):
        RoutingDecision(
            agent=AgentType.DIAGNOSIS,
            mode=RoutingMode.EXPERIMENTAL,
            status=RoutingStatus.REJECTED,
            selected_model=None,
            reason=reason,
            resource_failure=failure,
        )


def test_admission_metadata_legacy_serialization():
    decision = RoutingDecision(
        agent=AgentType.DIAGNOSIS,
        mode=RoutingMode.EXPERIMENTAL,
        status=RoutingStatus.REJECTED,
        selected_model=None,
        reason=RoutingReason.RESOURCE_CONSTRAINT,
        resource_failure=(
            ResourceFailureReason.INCOMPATIBLE_RESIDENT_MODEL
        ),
    )

    assert decision.to_dict() == {
        "agent": "diagnosis",
        "mode": "experimental",
        "status": "rejected",
        "selected_model": None,
        "reason": "resource_constraint",
        "production_approved": False,
    }


@pytest.mark.parametrize(
    "memory_free, expected",
    [
        (
            65,
            ResourceFailureReason.INCOMPATIBLE_RESIDENT_MODEL,
        ),
        (
            24,
            ResourceFailureReason.INSUFFICIENT_FREE_MEMORY,
        ),
        (
            None,
            ResourceFailureReason.MEMORY_INFORMATION_UNAVAILABLE,
        ),
    ],
)
def test_admission_metadata_combined_eligibility(
    memory_free,
    expected,
):
    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        ),
    )

    snapshot = make_classification_snapshot(
        memory_free=memory_free,
        loaded_models=(
            make_classification_loaded_model("qwen2.5:3b"),
        ),
    )

    decision = router.select_eligible(
        RoutingRequest(agent=AgentType.DIAGNOSIS),
        "Investigate database connection timeout.",
        snapshot,
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.selected_model is None
    assert decision.reason is RoutingReason.RESOURCE_CONSTRAINT
    assert decision.resource_failure is expected


def test_admission_metadata_success_has_no_failure():
    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        ),
    )

    decision = router.select_eligible(
        RoutingRequest(agent=AgentType.DIAGNOSIS),
        "Investigate database connection timeout.",
        make_classification_snapshot(),
    )

    assert decision.status is RoutingStatus.SELECTED
    assert decision.selected_model == "qwen2.5:1.5b"
    assert decision.resource_failure is None


def test_admission_metadata_missing_model():
    router = ModelRouter(
        policy=RoutingPolicy(
            mode=RoutingMode.EXPERIMENTAL,
        ),
    )

    snapshot = make_classification_snapshot(
        installed_models=(),
    )

    decision = router.select_eligible(
        RoutingRequest(agent=AgentType.DIAGNOSIS),
        "Investigate database connection timeout.",
        snapshot,
    )

    assert decision.status is RoutingStatus.REJECTED
    assert decision.reason is RoutingReason.MODEL_UNAVAILABLE
    assert decision.resource_failure is None

# ============================================================
# Recovery decision schemas
# ============================================================

from src.model_router import (
    RecoveryStatus,
    RecoveryReason,
    RecoveryDecision,
    classify_recovery_failure,
)

from src.llm_client import (
    LLMAdmissionError,
    LLMConnectionError,
    LLMResponseError,
    LLMContextBudgetError,
)


def test_recovery_schema_valid_candidate():
    decision = RecoveryDecision(
        status=RecoveryStatus.CANDIDATE_ALLOWED,
        reason=RecoveryReason.INCOMPATIBLE_RESIDENT_MODEL,
    )

    assert decision.candidate_allowed is True
    assert decision.production_approved is False


@pytest.mark.parametrize(
    "reason",
    [
        RecoveryReason.NON_RECOVERABLE_FAILURE,
        RecoveryReason.UNCLASSIFIED_FAILURE,
    ],
)
def test_recovery_schema_valid_blocked(reason):
    decision = RecoveryDecision(
        status=RecoveryStatus.BLOCKED,
        reason=reason,
    )

    assert decision.candidate_allowed is False
    assert decision.production_approved is False


@pytest.mark.parametrize(
    "status, reason",
    [
        (
            RecoveryStatus.BLOCKED,
            RecoveryReason.INCOMPATIBLE_RESIDENT_MODEL,
        ),
        (
            RecoveryStatus.CANDIDATE_ALLOWED,
            RecoveryReason.NON_RECOVERABLE_FAILURE,
        ),
        (
            RecoveryStatus.CANDIDATE_ALLOWED,
            RecoveryReason.UNCLASSIFIED_FAILURE,
        ),
    ],
)
def test_recovery_schema_inconsistent_decision(status, reason):
    with pytest.raises(ValueError):
        RecoveryDecision(status=status, reason=reason)


@pytest.mark.parametrize(
    "status",
    ["blocked", None, True, 123],
)
def test_recovery_schema_invalid_status(status):
    with pytest.raises(TypeError):
        RecoveryDecision(
            status=status,
            reason=RecoveryReason.NON_RECOVERABLE_FAILURE,
        )


@pytest.mark.parametrize(
    "reason",
    ["non_recoverable_failure", None, True, 123],
)
def test_recovery_schema_invalid_reason(reason):
    with pytest.raises(TypeError):
        RecoveryDecision(
            status=RecoveryStatus.BLOCKED,
            reason=reason,
        )


def test_recovery_schema_immutable():
    decision = RecoveryDecision(
        status=RecoveryStatus.BLOCKED,
        reason=RecoveryReason.NON_RECOVERABLE_FAILURE,
    )

    with pytest.raises(AttributeError):
        decision.status = RecoveryStatus.CANDIDATE_ALLOWED


def test_recovery_schema_serialization():
    decision = RecoveryDecision(
        status=RecoveryStatus.CANDIDATE_ALLOWED,
        reason=RecoveryReason.INCOMPATIBLE_RESIDENT_MODEL,
    )

    assert decision.to_dict() == {
        "status": "candidate_allowed",
        "reason": "incompatible_resident_model",
        "candidate_allowed": True,
        "production_approved": False,
    }


def test_recovery_schema_incompatible_resident_candidate():
    error = LLMAdmissionError(
        "Admission rejected.",
        reason="resource_constraint",
        resource_failure="incompatible_resident_model",
    )

    decision = classify_recovery_failure(error)

    assert decision.candidate_allowed is True
    assert decision.production_approved is False


@pytest.mark.parametrize(
    "failure",
    [
        item for item in ResourceFailureReason
        if item is not ResourceFailureReason.INCOMPATIBLE_RESIDENT_MODEL
    ],
)
def test_recovery_schema_other_resource_failures_blocked(failure):
    reason = (
        "model_identity_mismatch"
        if failure is ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH
        else "resource_constraint"
    )

    error = LLMAdmissionError(
        "Admission rejected.",
        reason=reason,
        resource_failure=failure.value,
    )

    decision = classify_recovery_failure(error)

    assert decision.status is RecoveryStatus.BLOCKED
    assert decision.candidate_allowed is False


@pytest.mark.parametrize(
    "reason",
    [
        "configuration_changed",
        "runtime_discovery_unavailable",
        "routing_candidate_changed",
        "model_unavailable",
        "model_identity_mismatch",
        "context_budget_exceeded",
        "resource_constraint",
        "unknown_reason",
    ],
)
def test_recovery_schema_other_admission_failures_blocked(reason):
    error = LLMAdmissionError(
        "Admission rejected.",
        reason=reason,
    )

    assert classify_recovery_failure(error).candidate_allowed is False


def test_recovery_schema_unknown_resource_failure_blocked():
    error = LLMAdmissionError(
        "Admission rejected.",
        reason="resource_constraint",
        resource_failure="unknown_failure",
    )

    assert classify_recovery_failure(error).candidate_allowed is False


def test_recovery_schema_legacy_message_cannot_authorize():
    error = LLMAdmissionError(
        "resource_constraint incompatible_resident_model"
    )

    decision = classify_recovery_failure(error)

    assert decision.status is RecoveryStatus.BLOCKED
    assert decision.reason is RecoveryReason.UNCLASSIFIED_FAILURE


@pytest.mark.parametrize(
    "error",
    [
        LLMConnectionError("Connection failed."),
        LLMResponseError("Invalid response."),
        LLMContextBudgetError("Context exceeded."),
        TimeoutError("Deadline exceeded."),
        ValueError("Invalid input."),
        RuntimeError("Unexpected failure."),
    ],
)
def test_recovery_schema_other_exceptions_blocked(error):
    assert classify_recovery_failure(error).candidate_allowed is False


@pytest.mark.parametrize("error", [None, "", 123, {}])
def test_recovery_schema_invalid_input(error):
    with pytest.raises(TypeError):
        classify_recovery_failure(error)


def test_recovery_schema_custom_exception_blocked():
    class CustomAdmissionError(LLMAdmissionError):
        pass

    error = CustomAdmissionError(
        "Admission rejected.",
        reason="resource_constraint",
        resource_failure="incompatible_resident_model",
    )

    assert classify_recovery_failure(error).candidate_allowed is False

# ============================================================
# Fallback policy and candidate registry
# ============================================================

from src.model_router import (
    FALLBACK_MODEL_CANDIDATES,
    FallbackPolicy,
    get_fallback_candidate,
)


def test_fallback_policy_default_disabled():
    policy = FallbackPolicy()

    assert policy.enabled is False
    assert policy.max_fallback_attempts == 1
    assert policy.production_approved is False


def test_fallback_policy_explicit_opt_in():
    policy = FallbackPolicy(enabled=True)

    assert policy.enabled is True
    assert policy.production_approved is False


@pytest.mark.parametrize(
    "enabled",
    [None, 0, 1, "true", [], {}],
)
def test_fallback_policy_invalid_enabled(enabled):
    with pytest.raises(TypeError):
        FallbackPolicy(enabled=enabled)


@pytest.mark.parametrize(
    "attempts",
    [None, True, False, 1.0, "1"],
)
def test_fallback_policy_invalid_attempt_type(attempts):
    with pytest.raises(TypeError):
        FallbackPolicy(max_fallback_attempts=attempts)


@pytest.mark.parametrize(
    "attempts",
    [-1, 0, 2, 3, 100],
)
def test_fallback_policy_invalid_attempt_limit(attempts):
    with pytest.raises(ValueError):
        FallbackPolicy(max_fallback_attempts=attempts)


def test_fallback_policy_immutable():
    policy = FallbackPolicy()

    with pytest.raises(AttributeError):
        policy.enabled = True


def test_fallback_policy_registry_immutable():
    with pytest.raises(TypeError):
        FALLBACK_MODEL_CANDIDATES[
            (AgentType.EVIDENCE, "qwen2.5:3b")
        ] = "qwen2.5:1.5b"


def test_fallback_policy_registry_exact_mapping():
    assert dict(FALLBACK_MODEL_CANDIDATES) == {
        (
            AgentType.DIAGNOSIS,
            "qwen2.5:1.5b",
        ): "qwen2.5:3b",
    }


@pytest.mark.parametrize("agent", list(AgentType))
@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize(
    "primary",
    ["qwen2.5:1.5b", "qwen2.5:3b"],
)
def test_fallback_policy_disabled_blocks_all_candidates(
    agent,
    mode,
    primary,
):
    assert get_fallback_candidate(
        agent,
        primary,
        mode,
        FallbackPolicy(),
    ) is None


@pytest.mark.parametrize("agent", list(AgentType))
@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize(
    "primary",
    ["qwen2.5:1.5b", "qwen2.5:3b"],
)
def test_fallback_policy_enabled_candidate_matrix(
    agent,
    mode,
    primary,
):
    expected = (
        "qwen2.5:3b"
        if (
            agent is AgentType.DIAGNOSIS
            and mode is RoutingMode.EXPERIMENTAL
            and primary == "qwen2.5:1.5b"
        )
        else None
    )

    assert get_fallback_candidate(
        agent,
        primary,
        mode,
        FallbackPolicy(enabled=True),
    ) == expected


@pytest.mark.parametrize(
    "agent",
    ["diagnosis", None, True],
)
def test_fallback_policy_invalid_agent(agent):
    with pytest.raises(TypeError):
        get_fallback_candidate(
            agent,
            "qwen2.5:1.5b",
            RoutingMode.EXPERIMENTAL,
            FallbackPolicy(enabled=True),
        )


@pytest.mark.parametrize(
    "mode",
    ["experimental", None, True],
)
def test_fallback_policy_invalid_mode(mode):
    with pytest.raises(TypeError):
        get_fallback_candidate(
            AgentType.DIAGNOSIS,
            "qwen2.5:1.5b",
            mode,
            FallbackPolicy(enabled=True),
        )


@pytest.mark.parametrize(
    "policy",
    [None, True, {}, "enabled"],
)
def test_fallback_policy_invalid_policy(policy):
    with pytest.raises(TypeError):
        get_fallback_candidate(
            AgentType.DIAGNOSIS,
            "qwen2.5:1.5b",
            RoutingMode.EXPERIMENTAL,
            policy,
        )


def test_fallback_policy_unknown_model_rejected():
    with pytest.raises(ValueError):
        get_fallback_candidate(
            AgentType.DIAGNOSIS,
            "unknown-model:latest",
            RoutingMode.EXPERIMENTAL,
            FallbackPolicy(enabled=True),
        )


def test_fallback_policy_no_reverse_transition():
    policy = FallbackPolicy(enabled=True)

    alternative = get_fallback_candidate(
        AgentType.DIAGNOSIS,
        "qwen2.5:1.5b",
        RoutingMode.EXPERIMENTAL,
        policy,
    )

    assert alternative == "qwen2.5:3b"

    assert get_fallback_candidate(
        AgentType.DIAGNOSIS,
        alternative,
        RoutingMode.EXPERIMENTAL,
        policy,
    ) is None

# ============================================================
# Recovery and fallback planning integration
# ============================================================

from src.model_router import (
    FallbackPlanStatus,
    FallbackPlanReason,
    FallbackPlan,
    plan_model_fallback,
)


def make_fallback_planning_error():
    return LLMAdmissionError(
        "Admission rejected.",
        reason="resource_constraint",
        resource_failure="incompatible_resident_model",
    )


def make_fallback_plan(**overrides):
    arguments = {
        "request": RoutingRequest(agent=AgentType.DIAGNOSIS),
        "primary_model": "qwen2.5:1.5b",
        "mode": RoutingMode.EXPERIMENTAL,
        "policy": FallbackPolicy(enabled=True),
        "error": make_fallback_planning_error(),
        "attempts_used": 0,
    }

    arguments.update(overrides)

    return plan_model_fallback(**arguments)


def test_fallback_planning_valid_candidate():
    plan = make_fallback_plan()

    assert plan.candidate_selected is True
    assert plan.primary_model == "qwen2.5:1.5b"
    assert plan.candidate_model == "qwen2.5:3b"
    assert plan.reason is FallbackPlanReason.CANDIDATE_SELECTED
    assert plan.production_approved is False


def test_fallback_planning_disabled():
    plan = make_fallback_plan(policy=FallbackPolicy())

    assert plan.candidate_selected is False
    assert plan.candidate_model is None
    assert plan.reason is FallbackPlanReason.FALLBACK_DISABLED


@pytest.mark.parametrize("attempts", [1, 2, 100])
def test_fallback_planning_attempt_limit(attempts):
    plan = make_fallback_plan(attempts_used=attempts)

    assert plan.candidate_model is None
    assert plan.reason is FallbackPlanReason.ATTEMPT_LIMIT_REACHED


@pytest.mark.parametrize("attempts", [True, False, None, "0", 0.0])
def test_fallback_planning_invalid_attempt_type(attempts):
    with pytest.raises(TypeError):
        make_fallback_plan(attempts_used=attempts)


@pytest.mark.parametrize("attempts", [-1, -100])
def test_fallback_planning_negative_attempts(attempts):
    with pytest.raises(ValueError):
        make_fallback_plan(attempts_used=attempts)


@pytest.mark.parametrize("agent", list(AgentType))
@pytest.mark.parametrize("mode", list(RoutingMode))
@pytest.mark.parametrize(
    "primary",
    ["qwen2.5:1.5b", "qwen2.5:3b"],
)
def test_fallback_planning_candidate_matrix(agent, mode, primary):
    plan = make_fallback_plan(
        request=RoutingRequest(agent=agent),
        mode=mode,
        primary_model=primary,
    )

    allowed = (
        agent is AgentType.DIAGNOSIS
        and mode is RoutingMode.EXPERIMENTAL
        and primary == "qwen2.5:1.5b"
    )

    assert plan.candidate_selected is allowed

    if allowed:
        assert plan.candidate_model == "qwen2.5:3b"
    else:
        assert plan.candidate_model is None
        assert plan.reason is FallbackPlanReason.NO_REGISTERED_CANDIDATE


@pytest.mark.parametrize(
    "failure",
    [
        item for item in ResourceFailureReason
        if item is not ResourceFailureReason.INCOMPATIBLE_RESIDENT_MODEL
    ],
)
def test_fallback_planning_unsafe_resources_blocked(failure):
    reason = (
        "model_identity_mismatch"
        if failure is ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH
        else "resource_constraint"
    )

    plan = make_fallback_plan(
        error=LLMAdmissionError(
            "Admission rejected.",
            reason=reason,
            resource_failure=failure.value,
        ),
    )

    assert plan.candidate_model is None
    assert plan.reason is FallbackPlanReason.RECOVERY_NOT_ALLOWED


@pytest.mark.parametrize(
    "error",
    [
        LLMConnectionError("Connection failed."),
        LLMResponseError("Invalid response."),
        LLMContextBudgetError("Context exceeded."),
        TimeoutError("Deadline exceeded."),
        LLMAdmissionError("Unclassified failure."),
        LLMAdmissionError(
            "Configuration changed.",
            reason="configuration_changed",
        ),
        LLMAdmissionError(
            "Discovery unavailable.",
            reason="runtime_discovery_unavailable",
        ),
        LLMAdmissionError(
            "Model unavailable.",
            reason="model_unavailable",
        ),
    ],
)
def test_fallback_planning_other_failures_blocked(error):
    plan = make_fallback_plan(error=error)

    assert plan.candidate_selected is False
    assert plan.reason is FallbackPlanReason.RECOVERY_NOT_ALLOWED


@pytest.mark.parametrize(
    "overrides",
    [
        {"request": None},
        {"request": "diagnosis"},
        {"mode": "experimental"},
        {"policy": True},
        {"error": None},
        {"error": "incompatible_resident_model"},
    ],
)
def test_fallback_planning_invalid_inputs(overrides):
    with pytest.raises(TypeError):
        make_fallback_plan(**overrides)


def test_fallback_planning_unknown_primary():
    with pytest.raises(ValueError):
        make_fallback_plan(primary_model="unknown-model:latest")


def test_fallback_planning_immutable():
    plan = make_fallback_plan()

    with pytest.raises(AttributeError):
        plan.candidate_model = "qwen2.5:1.5b"


def test_fallback_planning_serialization():
    plan = make_fallback_plan()

    assert plan.to_dict() == {
        "agent": "diagnosis",
        "primary_model": "qwen2.5:1.5b",
        "candidate_model": "qwen2.5:3b",
        "status": "candidate_selected",
        "reason": "candidate_selected",
        "production_approved": False,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"candidate_model": None},
        {"candidate_model": "qwen2.5:1.5b"},
        {"agent": AgentType.EVIDENCE},
        {"reason": FallbackPlanReason.FALLBACK_DISABLED},
        {"status": FallbackPlanStatus.BLOCKED},
    ],
)
def test_fallback_planning_invalid_selected_schema(overrides):
    arguments = {
        "agent": AgentType.DIAGNOSIS,
        "primary_model": "qwen2.5:1.5b",
        "candidate_model": "qwen2.5:3b",
        "status": FallbackPlanStatus.CANDIDATE_SELECTED,
        "reason": FallbackPlanReason.CANDIDATE_SELECTED,
    }

    arguments.update(overrides)

    with pytest.raises(ValueError):
        FallbackPlan(**arguments)


def test_fallback_planning_blocked_schema_invalid_reason():
    with pytest.raises(ValueError):
        FallbackPlan(
            agent=AgentType.DIAGNOSIS,
            primary_model="qwen2.5:1.5b",
            candidate_model=None,
            status=FallbackPlanStatus.BLOCKED,
            reason=FallbackPlanReason.CANDIDATE_SELECTED,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"agent": "diagnosis"},
        {"status": "blocked"},
        {"reason": "fallback_disabled"},
    ],
)
def test_fallback_planning_invalid_schema_types(overrides):
    arguments = {
        "agent": AgentType.DIAGNOSIS,
        "primary_model": "qwen2.5:1.5b",
        "candidate_model": None,
        "status": FallbackPlanStatus.BLOCKED,
        "reason": FallbackPlanReason.FALLBACK_DISABLED,
    }

    arguments.update(overrides)

    with pytest.raises(TypeError):
        FallbackPlan(**arguments)

# ============================================================
# Fallback runtime eligibility tests
# ============================================================

from src.model_router import (
    FallbackEligibilityReason,
    FallbackEligibilityDecision,
    evaluate_fallback_eligibility,
)


def make_fallback_eligibility_snapshot(**overrides):
    arguments = {
        "loaded_models": (
            make_classification_loaded_model("qwen2.5:3b"),
        ),
    }

    arguments.update(overrides)

    return make_classification_snapshot(**arguments)


def check_fallback_eligibility(**overrides):
    arguments = {
        "plan": make_fallback_plan(),
        "mode": RoutingMode.EXPERIMENTAL,
        "policy": FallbackPolicy(enabled=True),
        "snapshot": make_fallback_eligibility_snapshot(),
    }

    arguments.update(overrides)

    return evaluate_fallback_eligibility(**arguments)


def test_fallback_eligibility_valid_resident_candidate():
    decision = check_fallback_eligibility()

    assert decision.eligible is True
    assert decision.reason is FallbackEligibilityReason.ELIGIBLE
    assert decision.resource_failure is None
    assert decision.production_approved is False


def test_fallback_eligibility_blocked_plan():
    decision = check_fallback_eligibility(
        plan=make_fallback_plan(policy=FallbackPolicy()),
    )

    assert decision.eligible is False
    assert decision.reason is FallbackEligibilityReason.PLAN_BLOCKED


@pytest.mark.parametrize(
    "overrides",
    [
        {"policy": FallbackPolicy()},
        {"mode": RoutingMode.STATIC},
    ],
)
def test_fallback_eligibility_policy_rejected(overrides):
    decision = check_fallback_eligibility(**overrides)

    assert decision.eligible is False
    assert decision.reason is FallbackEligibilityReason.POLICY_REJECTED


def test_fallback_eligibility_candidate_not_resident():
    decision = check_fallback_eligibility(
        snapshot=make_fallback_eligibility_snapshot(
            loaded_models=(),
        ),
    )

    assert decision.eligible is False
    assert (
        decision.reason
        is FallbackEligibilityReason.CANDIDATE_NOT_RESIDENT
    )


def test_fallback_eligibility_candidate_not_installed():
    decision = check_fallback_eligibility(
        snapshot=make_fallback_eligibility_snapshot(
            installed_models=(),
        ),
    )

    assert decision.eligible is False
    assert decision.reason is FallbackEligibilityReason.MODEL_UNAVAILABLE


def test_fallback_eligibility_loaded_identity_mismatch():
    resident = resource_replace(
        make_classification_loaded_model("qwen2.5:3b"),
        digest="0" * 64,
    )

    decision = check_fallback_eligibility(
        snapshot=make_fallback_eligibility_snapshot(
            loaded_models=(resident,),
        ),
    )

    assert decision.eligible is False
    assert (
        decision.reason
        is FallbackEligibilityReason.MODEL_IDENTITY_MISMATCH
    )


@pytest.mark.parametrize(
    "overrides, expected",
    [
        (
            {"memory_free": 24},
            ResourceFailureReason.INSUFFICIENT_FREE_MEMORY,
        ),
        (
            {"memory_free": None},
            ResourceFailureReason.MEMORY_INFORMATION_UNAVAILABLE,
        ),
        (
            {"total_memory": 4 * 1024 ** 3},
            ResourceFailureReason.INSUFFICIENT_TOTAL_MEMORY,
        ),
    ],
)
def test_fallback_eligibility_memory_rejections(overrides, expected):
    decision = check_fallback_eligibility(
        snapshot=make_fallback_eligibility_snapshot(**overrides),
    )

    assert decision.eligible is False
    assert decision.reason is FallbackEligibilityReason.RESOURCE_CONSTRAINT
    assert decision.resource_failure is expected


@pytest.mark.parametrize(
    "offset, expected",
    [
        (-60, ResourceFailureReason.STALE_SNAPSHOT),
        (60, ResourceFailureReason.FUTURE_SNAPSHOT),
    ],
)
def test_fallback_eligibility_snapshot_freshness(offset, expected):
    decision = check_fallback_eligibility(
        snapshot=make_fallback_eligibility_snapshot(
            captured_at=resource_time.monotonic() + offset,
        ),
    )

    assert decision.eligible is False
    assert decision.resource_failure is expected


def test_fallback_eligibility_memory_boundary():
    decision = check_fallback_eligibility(
        snapshot=make_fallback_eligibility_snapshot(
            memory_free=25,
        ),
    )

    assert decision.eligible is True


@pytest.mark.parametrize("reverse", [False, True])
def test_fallback_eligibility_both_models_resident(reverse):
    residents = (
        make_classification_loaded_model("qwen2.5:1.5b"),
        make_classification_loaded_model("qwen2.5:3b"),
    )

    if reverse:
        residents = residents[::-1]

    decision = check_fallback_eligibility(
        snapshot=make_fallback_eligibility_snapshot(
            loaded_models=residents,
        ),
    )

    assert decision.eligible is False
    assert (
        decision.resource_failure
        is ResourceFailureReason.INCOMPATIBLE_RESIDENT_MODEL
    )


def test_fallback_eligibility_unknown_resident():
    unknown = resource_replace(
        make_classification_loaded_model("qwen2.5:1.5b"),
        model="unknown-model:latest",
    )

    decision = check_fallback_eligibility(
        snapshot=make_fallback_eligibility_snapshot(
            loaded_models=(
                make_classification_loaded_model("qwen2.5:3b"),
                unknown,
            ),
        ),
    )

    assert decision.eligible is False
    assert (
        decision.resource_failure
        is ResourceFailureReason.UNKNOWN_RESIDENT_MODEL
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"plan": None},
        {"mode": "experimental"},
        {"policy": True},
        {"snapshot": None},
    ],
)
def test_fallback_eligibility_invalid_inputs(overrides):
    with pytest.raises(TypeError):
        check_fallback_eligibility(**overrides)


def test_fallback_eligibility_immutable():
    decision = check_fallback_eligibility()

    with pytest.raises(AttributeError):
        decision.reason = FallbackEligibilityReason.PLAN_BLOCKED


def test_fallback_eligibility_serialization():
    decision = check_fallback_eligibility()

    assert decision.to_dict() == {
        "eligible": True,
        "reason": "eligible",
        "resource_failure": None,
        "production_approved": False,
    }


@pytest.mark.parametrize(
    "reason, failure",
    [
        (
            FallbackEligibilityReason.ELIGIBLE,
            ResourceFailureReason.INSUFFICIENT_FREE_MEMORY,
        ),
        (
            FallbackEligibilityReason.MODEL_IDENTITY_MISMATCH,
            ResourceFailureReason.INCOMPATIBLE_RESIDENT_MODEL,
        ),
        (
            FallbackEligibilityReason.RESOURCE_CONSTRAINT,
            ResourceFailureReason.EMBEDDING_IDENTITY_MISMATCH,
        ),
        (
            FallbackEligibilityReason.RESOURCE_CONSTRAINT,
            None,
        ),
    ],
)
def test_fallback_eligibility_inconsistent_schema(reason, failure):
    with pytest.raises(ValueError):
        FallbackEligibilityDecision(reason, failure)


@pytest.mark.parametrize(
    "reason",
    ["eligible", None, True],
)
def test_fallback_eligibility_invalid_reason(reason):
    with pytest.raises(TypeError):
        FallbackEligibilityDecision(reason)


def test_fallback_eligibility_invalid_resource_failure():
    with pytest.raises(TypeError):
        FallbackEligibilityDecision(
            FallbackEligibilityReason.RESOURCE_CONSTRAINT,
            "insufficient_free_memory",
        )

# ============================================================
# Fallback context and execution deadline tests
# ============================================================

from src.model_router import (
    FallbackBudgetReason,
    FallbackBudgetDecision,
    evaluate_fallback_budget,
)

from src.execution_budget import execution_deadline


def check_fallback_budget(**overrides):
    arguments = {
        "plan": make_fallback_plan(),
        "prompt": "Investigate database connection timeout.",
        "num_ctx": 8192,
        "num_predict": 768,
    }

    arguments.update(overrides)

    return evaluate_fallback_budget(**arguments)


def test_fallback_budget_valid_prompt():
    decision = check_fallback_budget()

    assert decision.eligible is True
    assert decision.reason is FallbackBudgetReason.ELIGIBLE
    assert decision.production_approved is False


def test_fallback_budget_blocked_plan():
    decision = check_fallback_budget(
        plan=make_fallback_plan(policy=FallbackPolicy()),
    )

    assert decision.eligible is False
    assert decision.reason is FallbackBudgetReason.PLAN_BLOCKED


def test_fallback_budget_exact_input_boundary():
    available = 8192 - 768 - 512

    decision = check_fallback_budget(
        prompt="a" * available,
    )

    assert decision.eligible is True


def test_fallback_budget_one_byte_over_boundary():
    available = 8192 - 768 - 512

    decision = check_fallback_budget(
        prompt="a" * (available + 1),
    )

    assert decision.eligible is False
    assert (
        decision.reason
        is FallbackBudgetReason.CONTEXT_BUDGET_EXCEEDED
    )


def test_fallback_budget_multibyte_input():
    available = 8192 - 768 - 512

    decision = check_fallback_budget(
        prompt="é" * (available // 2 + 1),
    )

    assert decision.eligible is False
    assert (
        decision.reason
        is FallbackBudgetReason.CONTEXT_BUDGET_EXCEEDED
    )


def test_fallback_budget_unsupported_model_context():
    capability = get_model_capability("qwen2.5:3b")

    decision = check_fallback_budget(
        num_ctx=capability.supported_context + 1,
    )

    assert decision.eligible is False
    assert (
        decision.reason
        is FallbackBudgetReason.MODEL_CONTEXT_UNSUPPORTED
    )


@pytest.mark.parametrize("num_predict", [7680, 8192, 9000])
def test_fallback_budget_no_input_capacity(num_predict):
    decision = check_fallback_budget(
        num_predict=num_predict,
    )

    assert decision.eligible is False
    assert (
        decision.reason
        is FallbackBudgetReason.CONTEXT_BUDGET_EXCEEDED
    )


def test_fallback_budget_expired_deadline():
    token = execution_deadline.set(
        resource_time.monotonic() - 1
    )

    try:
        decision = check_fallback_budget()

        assert decision.eligible is False
        assert (
            decision.reason
            is FallbackBudgetReason.EXECUTION_DEADLINE_EXCEEDED
        )
    finally:
        execution_deadline.reset(token)


def test_fallback_budget_active_deadline():
    deadline = resource_time.monotonic() + 60
    token = execution_deadline.set(deadline)

    try:
        decision = check_fallback_budget()

        assert decision.eligible is True
        assert execution_deadline.get() == deadline
    finally:
        execution_deadline.reset(token)


def test_fallback_budget_no_deadline():
    token = execution_deadline.set(None)

    try:
        assert check_fallback_budget().eligible is True
        assert execution_deadline.get() is None
    finally:
        execution_deadline.reset(token)


def test_fallback_budget_deadline_precedes_context():
    token = execution_deadline.set(
        resource_time.monotonic() - 1
    )

    try:
        decision = check_fallback_budget(
            prompt="a" * 20000,
        )

        assert (
            decision.reason
            is FallbackBudgetReason.EXECUTION_DEADLINE_EXCEEDED
        )
    finally:
        execution_deadline.reset(token)


def test_fallback_budget_expiry_during_validation(monkeypatch):
    import src.execution_budget as budget_module

    calls = []

    def simulated_budget():
        calls.append(True)

        if len(calls) > 1:
            raise TimeoutError("Execution deadline exceeded.")

        return 1.0

    monkeypatch.setattr(
        budget_module,
        "remaining_budget",
        simulated_budget,
    )

    decision = check_fallback_budget()

    assert decision.eligible is False
    assert (
        decision.reason
        is FallbackBudgetReason.EXECUTION_DEADLINE_EXCEEDED
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"plan": None},
        {"prompt": None},
        {"prompt": 123},
        {"prompt": []},
        {"num_ctx": True},
        {"num_ctx": "8192"},
        {"num_ctx": 8192.0},
        {"num_predict": True},
        {"num_predict": "768"},
        {"num_predict": None},
    ],
)
def test_fallback_budget_invalid_types(overrides):
    with pytest.raises(TypeError):
        check_fallback_budget(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"prompt": ""},
        {"prompt": "   "},
        {"num_ctx": 0},
        {"num_ctx": -1},
        {"num_predict": 0},
        {"num_predict": -1},
    ],
)
def test_fallback_budget_invalid_values(overrides):
    with pytest.raises(ValueError):
        check_fallback_budget(**overrides)


def test_fallback_budget_no_inference(monkeypatch):
    import urllib.request
    from src.llm_client import OllamaClient

    def prohibited(*args, **kwargs):
        pytest.fail("Budget validation attempted inference.")

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        prohibited,
    )

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        prohibited,
    )

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        prohibited,
    )

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        prohibited,
    )

    assert check_fallback_budget().eligible is True


def test_fallback_budget_immutable():
    decision = check_fallback_budget()

    with pytest.raises(AttributeError):
        decision.reason = FallbackBudgetReason.PLAN_BLOCKED


def test_fallback_budget_serialization():
    decision = check_fallback_budget()

    assert decision.to_dict() == {
        "eligible": True,
        "reason": "eligible",
        "production_approved": False,
    }


@pytest.mark.parametrize(
    "reason",
    ["eligible", None, True],
)
def test_fallback_budget_invalid_reason(reason):
    with pytest.raises(TypeError):
        FallbackBudgetDecision(reason)

# ============================================================
# Combined fallback safety gate tests
# ============================================================

from src.model_router import (
    FallbackSafetyReason,
    FallbackSafetyDecision,
    evaluate_fallback_safety,
)


def check_fallback_safety(**overrides):
    arguments = {
        "plan": make_fallback_plan(),
        "mode": RoutingMode.EXPERIMENTAL,
        "policy": FallbackPolicy(enabled=True),
        "snapshot": make_fallback_eligibility_snapshot(),
        "prompt": "Investigate database connection timeout.",
        "num_ctx": 8192,
        "num_predict": 768,
    }

    arguments.update(overrides)

    return evaluate_fallback_safety(**arguments)


def test_fallback_safety_valid_candidate():
    decision = check_fallback_safety()

    assert decision.eligible is True
    assert decision.reason is FallbackSafetyReason.ELIGIBLE
    assert decision.budget.eligible is True
    assert decision.runtime.eligible is True
    assert decision.production_approved is False


def test_fallback_safety_blocked_plan():
    decision = check_fallback_safety(
        plan=make_fallback_plan(policy=FallbackPolicy()),
    )

    assert decision.eligible is False
    assert decision.reason is FallbackSafetyReason.BUDGET_REJECTED
    assert decision.budget.reason is FallbackBudgetReason.PLAN_BLOCKED
    assert decision.runtime is None


def test_fallback_safety_context_rejection():
    decision = check_fallback_safety(
        prompt="a" * 20000,
    )

    assert decision.eligible is False
    assert decision.reason is FallbackSafetyReason.BUDGET_REJECTED
    assert (
        decision.budget.reason
        is FallbackBudgetReason.CONTEXT_BUDGET_EXCEEDED
    )
    assert decision.runtime is None


def test_fallback_safety_expired_deadline():
    token = execution_deadline.set(
        resource_time.monotonic() - 1
    )

    try:
        decision = check_fallback_safety()

        assert decision.eligible is False
        assert (
            decision.budget.reason
            is FallbackBudgetReason.EXECUTION_DEADLINE_EXCEEDED
        )
        assert decision.runtime is None
    finally:
        execution_deadline.reset(token)


@pytest.mark.parametrize(
    "overrides",
    [
        {"policy": FallbackPolicy()},
        {"mode": RoutingMode.STATIC},
    ],
)
def test_fallback_safety_policy_rejection(overrides):
    decision = check_fallback_safety(**overrides)

    assert decision.eligible is False
    assert decision.reason is FallbackSafetyReason.RUNTIME_REJECTED
    assert (
        decision.runtime.reason
        is FallbackEligibilityReason.POLICY_REJECTED
    )


@pytest.mark.parametrize(
    "overrides, expected",
    [
        (
            {"memory_free": 24},
            ResourceFailureReason.INSUFFICIENT_FREE_MEMORY,
        ),
        (
            {"memory_free": None},
            ResourceFailureReason.MEMORY_INFORMATION_UNAVAILABLE,
        ),
        (
            {"total_memory": 4 * 1024 ** 3},
            ResourceFailureReason.INSUFFICIENT_TOTAL_MEMORY,
        ),
    ],
)
def test_fallback_safety_memory_rejection(overrides, expected):
    decision = check_fallback_safety(
        snapshot=make_fallback_eligibility_snapshot(**overrides),
    )

    assert decision.eligible is False
    assert decision.reason is FallbackSafetyReason.RUNTIME_REJECTED
    assert decision.runtime.resource_failure is expected


@pytest.mark.parametrize(
    "offset, expected",
    [
        (-60, ResourceFailureReason.STALE_SNAPSHOT),
        (60, ResourceFailureReason.FUTURE_SNAPSHOT),
    ],
)
def test_fallback_safety_snapshot_rejection(offset, expected):
    decision = check_fallback_safety(
        snapshot=make_fallback_eligibility_snapshot(
            captured_at=resource_time.monotonic() + offset,
        ),
    )

    assert decision.eligible is False
    assert decision.runtime.resource_failure is expected


def test_fallback_safety_candidate_not_resident():
    decision = check_fallback_safety(
        snapshot=make_fallback_eligibility_snapshot(
            loaded_models=(),
        ),
    )

    assert decision.eligible is False
    assert (
        decision.runtime.reason
        is FallbackEligibilityReason.CANDIDATE_NOT_RESIDENT
    )


def test_fallback_safety_candidate_identity_mismatch():
    resident = resource_replace(
        make_classification_loaded_model("qwen2.5:3b"),
        digest="0" * 64,
    )

    decision = check_fallback_safety(
        snapshot=make_fallback_eligibility_snapshot(
            loaded_models=(resident,),
        ),
    )

    assert decision.eligible is False
    assert (
        decision.runtime.reason
        is FallbackEligibilityReason.MODEL_IDENTITY_MISMATCH
    )


def test_fallback_safety_budget_short_circuit(monkeypatch):
    import src.model_router as router_module

    def prohibited(*args, **kwargs):
        pytest.fail("Runtime validation should not execute.")

    monkeypatch.setattr(
        router_module,
        "evaluate_fallback_eligibility",
        prohibited,
    )

    decision = check_fallback_safety(
        prompt="a" * 20000,
    )

    assert decision.eligible is False
    assert decision.runtime is None


def test_fallback_safety_final_deadline_check(monkeypatch):
    import src.execution_budget as budget_module

    calls = []

    def simulated_budget():
        calls.append(True)

        if len(calls) >= 3:
            raise TimeoutError("Execution deadline exceeded.")

        return 1.0

    monkeypatch.setattr(
        budget_module,
        "remaining_budget",
        simulated_budget,
    )

    decision = check_fallback_safety()

    assert len(calls) == 3
    assert decision.eligible is False
    assert (
        decision.budget.reason
        is FallbackBudgetReason.EXECUTION_DEADLINE_EXCEEDED
    )


def test_fallback_safety_preserves_deadline():
    deadline = resource_time.monotonic() + 60
    token = execution_deadline.set(deadline)

    try:
        assert check_fallback_safety().eligible is True
        assert execution_deadline.get() == deadline
    finally:
        execution_deadline.reset(token)


def test_fallback_safety_no_inference(monkeypatch):
    import urllib.request
    from src.llm_client import OllamaClient

    def prohibited(*args, **kwargs):
        pytest.fail("Safety gate attempted inference.")

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        prohibited,
    )
    monkeypatch.setattr(
        OllamaClient,
        "_request",
        prohibited,
    )
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        prohibited,
    )
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        prohibited,
    )

    assert check_fallback_safety().eligible is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"plan": None},
        {"mode": "experimental"},
        {"policy": True},
        {"snapshot": None},
        {"prompt": None},
        {"num_ctx": True},
        {"num_predict": "768"},
    ],
)
def test_fallback_safety_invalid_inputs(overrides):
    with pytest.raises(TypeError):
        check_fallback_safety(**overrides)


def test_fallback_safety_immutable():
    decision = check_fallback_safety()

    with pytest.raises(AttributeError):
        decision.reason = FallbackSafetyReason.BUDGET_REJECTED


def test_fallback_safety_serialization():
    decision = check_fallback_safety()
    result = decision.to_dict()

    assert result == {
        "eligible": True,
        "reason": "eligible",
        "budget": decision.budget.to_dict(),
        "runtime": decision.runtime.to_dict(),
        "production_approved": False,
    }


@pytest.mark.parametrize(
    "reason, budget_allowed, runtime_allowed",
    [
        (FallbackSafetyReason.ELIGIBLE, False, True),
        (FallbackSafetyReason.ELIGIBLE, True, False),
        (FallbackSafetyReason.ELIGIBLE, True, None),
        (FallbackSafetyReason.BUDGET_REJECTED, True, None),
        (FallbackSafetyReason.BUDGET_REJECTED, False, True),
        (FallbackSafetyReason.RUNTIME_REJECTED, False, False),
        (FallbackSafetyReason.RUNTIME_REJECTED, True, True),
        (FallbackSafetyReason.RUNTIME_REJECTED, True, None),
    ],
)
def test_fallback_safety_inconsistent_schema(
    reason,
    budget_allowed,
    runtime_allowed,
):
    budget = FallbackBudgetDecision(
        FallbackBudgetReason.ELIGIBLE
        if budget_allowed
        else FallbackBudgetReason.CONTEXT_BUDGET_EXCEEDED
    )

    runtime = None

    if runtime_allowed is not None:
        runtime = FallbackEligibilityDecision(
            FallbackEligibilityReason.ELIGIBLE
            if runtime_allowed
            else FallbackEligibilityReason.CANDIDATE_NOT_RESIDENT
        )

    with pytest.raises(ValueError):
        FallbackSafetyDecision(reason, budget, runtime)


@pytest.mark.parametrize(
    "overrides",
    [
        {"reason": "eligible"},
        {"budget": None},
        {"runtime": True},
    ],
)
def test_fallback_safety_invalid_schema_types(overrides):
    arguments = {
        "reason": FallbackSafetyReason.ELIGIBLE,
        "budget": FallbackBudgetDecision(
            FallbackBudgetReason.ELIGIBLE
        ),
        "runtime": FallbackEligibilityDecision(
            FallbackEligibilityReason.ELIGIBLE
        ),
    }

    arguments.update(overrides)

    with pytest.raises(TypeError):
        FallbackSafetyDecision(**arguments)

# ============================================================
# Bounded fallback attempt controller tests
# ============================================================

from src.model_router import (
    FallbackExecutionStatus,
    FallbackExecutionError,
    FallbackAttemptController,
)


def make_fallback_controller():
    return FallbackAttemptController(
        FallbackPolicy(enabled=True)
    )


def test_fallback_controller_initial_state():
    controller = make_fallback_controller()

    assert controller.status is FallbackExecutionStatus.READY
    assert controller.attempts_used == 0
    assert controller.remaining_attempts == 1
    assert controller.production_approved is False


def test_fallback_controller_disabled():
    controller = FallbackAttemptController(FallbackPolicy())

    assert controller.remaining_attempts == 0

    with pytest.raises(FallbackExecutionError):
        controller.begin(
            make_fallback_plan(),
            check_fallback_safety(),
        )

    assert controller.attempts_used == 0
    assert controller.status is FallbackExecutionStatus.READY


def test_fallback_controller_consumes_attempt():
    controller = make_fallback_controller()

    controller.begin(
        make_fallback_plan(),
        check_fallback_safety(),
    )

    assert controller.attempts_used == 1
    assert controller.remaining_attempts == 0
    assert controller.status is FallbackExecutionStatus.RUNNING


@pytest.mark.parametrize("success", [True, False])
def test_fallback_controller_terminal_state(success):
    controller = make_fallback_controller()

    controller.begin(
        make_fallback_plan(),
        check_fallback_safety(),
    )

    controller.finish(success=success)

    expected = (
        FallbackExecutionStatus.SUCCEEDED
        if success
        else FallbackExecutionStatus.FAILED
    )

    assert controller.status is expected
    assert controller.attempts_used == 1
    assert controller.remaining_attempts == 0


@pytest.mark.parametrize("success", [True, False])
def test_fallback_controller_terminal_reuse_blocked(success):
    controller = make_fallback_controller()
    plan = make_fallback_plan()
    safety = check_fallback_safety()

    controller.begin(plan, safety)
    controller.finish(success=success)

    with pytest.raises(FallbackExecutionError):
        controller.begin(plan, safety)

    assert controller.attempts_used == 1


def test_fallback_controller_running_reuse_blocked():
    controller = make_fallback_controller()
    plan = make_fallback_plan()
    safety = check_fallback_safety()

    controller.begin(plan, safety)

    with pytest.raises(FallbackExecutionError):
        controller.begin(plan, safety)

    assert controller.attempts_used == 1


def test_fallback_controller_blocked_plan():
    controller = make_fallback_controller()

    plan = make_fallback_plan(policy=FallbackPolicy())

    with pytest.raises(FallbackExecutionError):
        controller.begin(plan, check_fallback_safety())

    assert controller.attempts_used == 0


def test_fallback_controller_unsafe_candidate():
    controller = make_fallback_controller()

    safety = check_fallback_safety(
        snapshot=make_fallback_eligibility_snapshot(
            memory_free=24,
        ),
    )

    with pytest.raises(FallbackExecutionError):
        controller.begin(make_fallback_plan(), safety)

    assert controller.attempts_used == 0


def test_fallback_controller_expired_deadline():
    controller = make_fallback_controller()
    plan = make_fallback_plan()
    safety = check_fallback_safety()

    token = execution_deadline.set(
        resource_time.monotonic() - 1
    )

    try:
        with pytest.raises(TimeoutError):
            controller.begin(plan, safety)

        assert controller.attempts_used == 0
        assert controller.status is FallbackExecutionStatus.READY
    finally:
        execution_deadline.reset(token)


def test_fallback_controller_preserves_deadline():
    controller = make_fallback_controller()

    deadline = resource_time.monotonic() + 60
    token = execution_deadline.set(deadline)

    try:
        controller.begin(
            make_fallback_plan(),
            check_fallback_safety(),
        )

        controller.finish(success=True)

        assert execution_deadline.get() == deadline
    finally:
        execution_deadline.reset(token)


@pytest.mark.parametrize("success", [True, False])
def test_fallback_controller_finish_without_begin(success):
    controller = make_fallback_controller()

    with pytest.raises(FallbackExecutionError):
        controller.finish(success=success)


@pytest.mark.parametrize("success", [True, False])
def test_fallback_controller_double_finish(success):
    controller = make_fallback_controller()

    controller.begin(
        make_fallback_plan(),
        check_fallback_safety(),
    )

    controller.finish(success=success)

    with pytest.raises(FallbackExecutionError):
        controller.finish(success=not success)


@pytest.mark.parametrize("policy", [None, True, {}, "enabled"])
def test_fallback_controller_invalid_policy(policy):
    with pytest.raises(TypeError):
        FallbackAttemptController(policy)


@pytest.mark.parametrize(
    "overrides",
    [
        {"plan": None},
        {"plan": {}},
        {"safety": None},
        {"safety": True},
    ],
)
def test_fallback_controller_invalid_inputs(overrides):
    controller = make_fallback_controller()

    arguments = {
        "plan": make_fallback_plan(),
        "safety": check_fallback_safety(),
    }

    arguments.update(overrides)

    with pytest.raises(TypeError):
        controller.begin(**arguments)

    assert controller.attempts_used == 0


@pytest.mark.parametrize("success", [None, 1, 0, "true"])
def test_fallback_controller_invalid_outcome(success):
    controller = make_fallback_controller()

    controller.begin(
        make_fallback_plan(),
        check_fallback_safety(),
    )

    with pytest.raises(TypeError):
        controller.finish(success=success)

    assert controller.status is FallbackExecutionStatus.RUNNING


@pytest.mark.parametrize(
    "attribute",
    ["status", "attempts_used", "remaining_attempts"],
)
def test_fallback_controller_read_only_properties(attribute):
    controller = make_fallback_controller()

    with pytest.raises(AttributeError):
        setattr(controller, attribute, 100)


def test_fallback_controller_serialization():
    controller = make_fallback_controller()

    assert controller.to_dict() == {
        "status": "ready",
        "attempts_used": 0,
        "remaining_attempts": 1,
        "production_approved": False,
    }

    controller.begin(
        make_fallback_plan(),
        check_fallback_safety(),
    )

    controller.finish(success=False)

    assert controller.to_dict() == {
        "status": "failed",
        "attempts_used": 1,
        "remaining_attempts": 0,
        "production_approved": False,
    }


def test_fallback_controller_concurrent_attempts():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    controller = make_fallback_controller()
    plan = make_fallback_plan()
    safety = check_fallback_safety()
    barrier = Barrier(8)

    def attempt():
        barrier.wait(timeout=5)

        try:
            controller.begin(plan, safety)
            return True
        except FallbackExecutionError:
            return False

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(
            lambda _: attempt(),
            range(8),
        ))

    assert results.count(True) == 1
    assert results.count(False) == 7
    assert controller.attempts_used == 1

    controller.finish(success=True)


def test_fallback_controller_no_inference(monkeypatch):
    from src.llm_client import OllamaClient

    def prohibited(*args, **kwargs):
        pytest.fail("Controller attempted inference.")

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        prohibited,
    )

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        prohibited,
    )

    controller = make_fallback_controller()

    controller.begin(
        make_fallback_plan(),
        check_fallback_safety(),
    )

    controller.finish(success=True)

# ============================================================
# Guarded fallback client construction tests
# ============================================================

from src.model_router import build_guarded_fallback_client


def make_fallback_client_arguments():
    from src.llm_client import OllamaClient

    policy = FallbackPolicy(enabled=True)
    controller = FallbackAttemptController(policy)
    plan = make_fallback_plan(policy=policy)

    controller.begin(plan, check_fallback_safety())

    primary = OllamaClient(
        model="qwen2.5:1.5b",
        num_ctx=8192,
        num_predict=768,
        timeout=120,
        max_retries=1,
        admission_guard=lambda prompt: None,
    )

    return {
        "plan": plan,
        "mode": RoutingMode.EXPERIMENTAL,
        "policy": policy,
        "primary_client": primary,
        "snapshot_provider": make_fallback_eligibility_snapshot,
        "controller": controller,
    }


def test_guarded_fallback_client_configuration():
    arguments = make_fallback_client_arguments()
    primary = arguments["primary_client"]

    client = build_guarded_fallback_client(**arguments)

    assert client is not primary
    assert client.model == "qwen2.5:3b"
    assert client.base_url == "http://localhost:11434"
    assert client.num_ctx == primary.num_ctx
    assert client.num_predict == primary.num_predict
    assert client.timeout == primary.timeout
    assert client.max_retries == 0
    assert callable(client.admission_guard)

    assert primary.model == "qwen2.5:1.5b"
    assert primary.max_retries == 1


def test_guarded_fallback_client_fresh_discovery():
    arguments = make_fallback_client_arguments()
    calls = []

    def provider():
        calls.append(True)
        return make_fallback_eligibility_snapshot()

    arguments["snapshot_provider"] = provider

    client = build_guarded_fallback_client(**arguments)

    assert calls == []

    client.admission_guard("Investigate database timeout.")

    assert calls == [True]


def test_guarded_fallback_client_single_admission():
    client = build_guarded_fallback_client(
        **make_fallback_client_arguments()
    )

    client.admission_guard("Investigate database timeout.")

    with pytest.raises(LLMAdmissionError) as caught:
        client.admission_guard("Investigate database timeout.")

    assert caught.value.reason == "fallback_admission_already_used"


@pytest.mark.parametrize(
    "snapshot_overrides",
    [
        {"memory_free": 24},
        {"memory_free": None},
        {"loaded_models": ()},
        {"installed_models": ()},
        {"total_memory": 4 * 1024 ** 3},
    ],
)
def test_guarded_fallback_client_unsafe_runtime(snapshot_overrides):
    arguments = make_fallback_client_arguments()

    arguments["snapshot_provider"] = (
        lambda: make_fallback_eligibility_snapshot(
            **snapshot_overrides
        )
    )

    client = build_guarded_fallback_client(**arguments)

    with pytest.raises(LLMAdmissionError) as caught:
        client.admission_guard("Investigate database timeout.")

    assert caught.value.reason == "fallback_safety_rejected"


def test_guarded_fallback_client_discovery_failure():
    arguments = make_fallback_client_arguments()

    def provider():
        raise RuntimeDiscoveryError("Discovery failed.")

    arguments["snapshot_provider"] = provider

    client = build_guarded_fallback_client(**arguments)

    with pytest.raises(LLMAdmissionError) as caught:
        client.admission_guard("Investigate database timeout.")

    assert caught.value.reason == "fallback_discovery_unavailable"


def test_guarded_fallback_client_invalid_snapshot():
    arguments = make_fallback_client_arguments()
    arguments["snapshot_provider"] = lambda: None

    client = build_guarded_fallback_client(**arguments)

    with pytest.raises(LLMAdmissionError) as caught:
        client.admission_guard("Investigate database timeout.")

    assert caught.value.reason == "fallback_snapshot_invalid"


def test_guarded_fallback_client_context_rejection():
    client = build_guarded_fallback_client(
        **make_fallback_client_arguments()
    )

    with pytest.raises(LLMAdmissionError) as caught:
        client.admission_guard("a" * 20000)

    assert caught.value.reason == "fallback_safety_rejected"


@pytest.mark.parametrize(
    "attribute, value",
    [
        ("model", "qwen2.5:1.5b"),
        ("base_url", "http://example.com"),
        ("num_ctx", 4096),
        ("num_predict", 256),
        ("timeout", 999),
        ("max_retries", 1),
    ],
)
def test_guarded_fallback_client_configuration_mutation(
    attribute,
    value,
):
    client = build_guarded_fallback_client(
        **make_fallback_client_arguments()
    )

    setattr(client, attribute, value)

    with pytest.raises(LLMAdmissionError) as caught:
        client.admission_guard("Investigate database timeout.")

    assert caught.value.reason == "fallback_configuration_changed"


def test_guarded_fallback_client_primary_mutation():
    arguments = make_fallback_client_arguments()

    client = build_guarded_fallback_client(**arguments)

    arguments["primary_client"].model = "qwen2.5:3b"

    with pytest.raises(LLMAdmissionError) as caught:
        client.admission_guard("Investigate database timeout.")

    assert caught.value.reason == "fallback_configuration_changed"


def test_guarded_fallback_client_mutation_during_discovery():
    arguments = make_fallback_client_arguments()

    def provider():
        arguments["primary_client"].num_ctx = 4096
        return make_fallback_eligibility_snapshot()

    arguments["snapshot_provider"] = provider

    client = build_guarded_fallback_client(**arguments)

    with pytest.raises(LLMAdmissionError) as caught:
        client.admission_guard("Investigate database timeout.")

    assert caught.value.reason == "fallback_configuration_changed"


def test_guarded_fallback_client_expired_deadline():
    client = build_guarded_fallback_client(
        **make_fallback_client_arguments()
    )

    token = execution_deadline.set(
        resource_time.monotonic() - 1
    )

    try:
        with pytest.raises(TimeoutError):
            client.admission_guard("Investigate database timeout.")
    finally:
        execution_deadline.reset(token)


def test_guarded_fallback_client_inactive_controller():
    arguments = make_fallback_client_arguments()

    client = build_guarded_fallback_client(**arguments)

    arguments["controller"].finish(success=False)

    with pytest.raises(LLMAdmissionError) as caught:
        client.admission_guard("Investigate database timeout.")

    assert caught.value.reason == "fallback_attempt_inactive"


def test_guarded_fallback_client_unstarted_controller():
    arguments = make_fallback_client_arguments()

    arguments["controller"] = FallbackAttemptController(
        arguments["policy"]
    )

    with pytest.raises(FallbackExecutionError):
        build_guarded_fallback_client(**arguments)


def test_guarded_fallback_client_policy_mismatch():
    arguments = make_fallback_client_arguments()
    arguments["policy"] = FallbackPolicy(enabled=True)

    with pytest.raises(FallbackExecutionError):
        build_guarded_fallback_client(**arguments)


def test_guarded_fallback_client_static_mode_blocked():
    arguments = make_fallback_client_arguments()
    arguments["mode"] = RoutingMode.STATIC

    with pytest.raises(FallbackExecutionError):
        build_guarded_fallback_client(**arguments)


def test_guarded_fallback_client_nonlocal_primary():
    arguments = make_fallback_client_arguments()
    arguments["primary_client"].base_url = "http://example.com"

    with pytest.raises(FallbackExecutionError):
        build_guarded_fallback_client(**arguments)


def test_guarded_fallback_client_unguarded_primary():
    from src.llm_client import OllamaClient

    arguments = make_fallback_client_arguments()

    arguments["primary_client"] = OllamaClient(
        model="qwen2.5:1.5b"
    )

    with pytest.raises(FallbackExecutionError):
        build_guarded_fallback_client(**arguments)


@pytest.mark.parametrize(
    "overrides",
    [
        {"plan": None},
        {"mode": "experimental"},
        {"policy": True},
        {"primary_client": None},
        {"snapshot_provider": None},
        {"controller": None},
    ],
)
def test_guarded_fallback_client_invalid_inputs(overrides):
    arguments = make_fallback_client_arguments()
    arguments.update(overrides)

    with pytest.raises(TypeError):
        build_guarded_fallback_client(**arguments)


def test_guarded_fallback_client_no_inference(monkeypatch):
    import urllib.request
    from src.llm_client import OllamaClient

    def prohibited(*args, **kwargs):
        pytest.fail("Client construction attempted inference.")

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        prohibited,
    )

    monkeypatch.setattr(OllamaClient, "_request", prohibited)
    monkeypatch.setattr(urllib.request, "urlopen", prohibited)
    monkeypatch.setattr(urllib.request, "build_opener", prohibited)

    client = build_guarded_fallback_client(
        **make_fallback_client_arguments()
    )

    client.admission_guard("Investigate database timeout.")

# ============================================================
# Single-use guarded fallback execution tests
# ============================================================

from src.model_router import execute_guarded_fallback
from pydantic import BaseModel as FallbackTestBaseModel


class FallbackExecutionTestResponse(FallbackTestBaseModel):
    answer: str


def make_fallback_execution_arguments():
    from src.llm_client import OllamaClient

    policy = FallbackPolicy(enabled=True)

    return {
        "plan": make_fallback_plan(policy=policy),
        "mode": RoutingMode.EXPERIMENTAL,
        "policy": policy,
        "primary_client": OllamaClient(
            model="qwen2.5:1.5b",
            num_ctx=8192,
            num_predict=768,
            timeout=120,
            admission_guard=lambda prompt: None,
        ),
        "snapshot_provider": make_fallback_eligibility_snapshot,
        "controller": FallbackAttemptController(policy),
        "prompt": "Investigate database timeout.",
        "response_schema": FallbackExecutionTestResponse,
    }


def mock_fallback_execution_transport(
    monkeypatch,
    *,
    answer="Validated diagnosis.",
    error=None,
):
    import io
    import json
    import urllib.request

    requests = []

    class MockOpener:
        def open(self, request, timeout=None):
            requests.append({
                "url": request.full_url,
                "payload": json.loads(request.data),
                "timeout": timeout,
            })

            if error is not None:
                raise error

            return io.BytesIO(
                json.dumps({
                    "done": True,
                    "done_reason": "stop",
                    "response": json.dumps({
                        "answer": answer,
                    }),
                }).encode("utf-8")
            )

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *args: MockOpener(),
    )

    def prohibited(*args, **kwargs):
        pytest.fail("Unguarded inference attempted.")

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        prohibited,
    )

    return requests


def test_fallback_execution_success(monkeypatch):
    arguments = make_fallback_execution_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    result = execute_guarded_fallback(**arguments)

    assert result.answer == "Validated diagnosis."
    assert len(requests) == 1

    payload = requests[0]["payload"]

    assert payload["model"] == "qwen2.5:3b"
    assert payload["prompt"] == arguments["prompt"]
    assert payload["options"]["num_ctx"] == 8192
    assert payload["options"]["num_predict"] == 768

    assert requests[0]["url"] == (
        "http://localhost:11434/api/generate"
    )

    controller = arguments["controller"]

    assert controller.status is FallbackExecutionStatus.SUCCEEDED
    assert controller.attempts_used == 1
    assert controller.remaining_attempts == 0
    assert arguments["primary_client"].model == "qwen2.5:1.5b"


def test_fallback_execution_two_runtime_checks(monkeypatch):
    arguments = make_fallback_execution_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)
    snapshots = []

    def provider():
        snapshots.append(True)
        return make_fallback_eligibility_snapshot()

    arguments["snapshot_provider"] = provider

    execute_guarded_fallback(**arguments)

    assert len(snapshots) == 2
    assert len(requests) == 1


def test_fallback_execution_preliminary_rejection(monkeypatch):
    arguments = make_fallback_execution_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    arguments["snapshot_provider"] = (
        lambda: make_fallback_eligibility_snapshot(
            memory_free=24,
        )
    )

    with pytest.raises(LLMAdmissionError):
        execute_guarded_fallback(**arguments)

    assert requests == []
    assert arguments["controller"].attempts_used == 0
    assert (
        arguments["controller"].status
        is FallbackExecutionStatus.READY
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"memory_free": 24},
        {"memory_free": None},
        {"loaded_models": ()},
        {"installed_models": ()},
    ],
)
def test_fallback_execution_runtime_changed(
    monkeypatch,
    overrides,
):
    arguments = make_fallback_execution_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    snapshots = iter([
        make_fallback_eligibility_snapshot(),
        make_fallback_eligibility_snapshot(**overrides),
    ])

    arguments["snapshot_provider"] = lambda: next(snapshots)

    with pytest.raises(LLMAdmissionError):
        execute_guarded_fallback(**arguments)

    assert requests == []
    assert arguments["controller"].attempts_used == 1
    assert (
        arguments["controller"].status
        is FallbackExecutionStatus.FAILED
    )


def test_fallback_execution_transport_failure(monkeypatch):
    from urllib.error import URLError

    arguments = make_fallback_execution_arguments()

    requests = mock_fallback_execution_transport(
        monkeypatch,
        error=URLError("Connection failed."),
    )

    with pytest.raises(LLMConnectionError):
        execute_guarded_fallback(**arguments)

    assert len(requests) == 1
    assert arguments["controller"].attempts_used == 1
    assert (
        arguments["controller"].status
        is FallbackExecutionStatus.FAILED
    )


def test_fallback_execution_invalid_response(monkeypatch):
    arguments = make_fallback_execution_arguments()

    requests = mock_fallback_execution_transport(
        monkeypatch,
        answer=None,
    )

    with pytest.raises(LLMResponseError):
        execute_guarded_fallback(**arguments)

    assert len(requests) == 1
    assert (
        arguments["controller"].status
        is FallbackExecutionStatus.FAILED
    )


def test_fallback_execution_successful_reuse_blocked(monkeypatch):
    arguments = make_fallback_execution_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    execute_guarded_fallback(**arguments)

    with pytest.raises(FallbackExecutionError):
        execute_guarded_fallback(**arguments)

    assert len(requests) == 1


def test_fallback_execution_failed_reuse_blocked(monkeypatch):
    from urllib.error import URLError

    arguments = make_fallback_execution_arguments()

    requests = mock_fallback_execution_transport(
        monkeypatch,
        error=URLError("Connection failed."),
    )

    with pytest.raises(LLMConnectionError):
        execute_guarded_fallback(**arguments)

    with pytest.raises(FallbackExecutionError):
        execute_guarded_fallback(**arguments)

    assert len(requests) == 1


def test_fallback_execution_duplicate_client_blocked():
    arguments = make_fallback_client_arguments()

    build_guarded_fallback_client(**arguments)

    with pytest.raises(FallbackExecutionError):
        build_guarded_fallback_client(**arguments)


def test_fallback_execution_concurrent_client_claim():
    from concurrent.futures import ThreadPoolExecutor

    arguments = make_fallback_client_arguments()

    def claim(_):
        try:
            build_guarded_fallback_client(**arguments)
            return True
        except FallbackExecutionError:
            return False

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(claim, range(8)))

    assert results.count(True) == 1
    assert results.count(False) == 7


def test_fallback_execution_expired_deadline(monkeypatch):
    arguments = make_fallback_execution_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    token = execution_deadline.set(
        resource_time.monotonic() - 1
    )

    try:
        with pytest.raises(TimeoutError):
            execute_guarded_fallback(**arguments)

        assert requests == []
        assert arguments["controller"].attempts_used == 0
    finally:
        execution_deadline.reset(token)


def test_fallback_execution_preserves_deadline(monkeypatch):
    arguments = make_fallback_execution_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    deadline = resource_time.monotonic() + 60
    token = execution_deadline.set(deadline)

    try:
        execute_guarded_fallback(**arguments)

        assert execution_deadline.get() == deadline
        assert 0 < requests[0]["timeout"] <= 60
    finally:
        execution_deadline.reset(token)


def test_fallback_execution_construction_failure(monkeypatch):
    import src.model_router as router_module

    arguments = make_fallback_execution_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    def fail(*args, **kwargs):
        raise FallbackExecutionError("Construction failed.")

    monkeypatch.setattr(
        router_module,
        "build_guarded_fallback_client",
        fail,
    )

    with pytest.raises(FallbackExecutionError):
        execute_guarded_fallback(**arguments)

    assert requests == []
    assert arguments["controller"].attempts_used == 1
    assert (
        arguments["controller"].status
        is FallbackExecutionStatus.FAILED
    )


def test_fallback_execution_configuration_changed(monkeypatch):
    arguments = make_fallback_execution_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    def provider():
        arguments["primary_client"].num_ctx = 4096
        return make_fallback_eligibility_snapshot()

    arguments["snapshot_provider"] = provider

    with pytest.raises(LLMAdmissionError) as caught:
        execute_guarded_fallback(**arguments)

    assert caught.value.reason == "fallback_configuration_changed"
    assert requests == []
    assert arguments["controller"].attempts_used == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"plan": None},
        {"mode": "experimental"},
        {"policy": True},
        {"primary_client": None},
        {"snapshot_provider": None},
        {"controller": None},
        {"prompt": None},
        {"response_schema": dict},
    ],
)
def test_fallback_execution_invalid_inputs(overrides):
    arguments = make_fallback_execution_arguments()
    arguments.update(overrides)

    with pytest.raises(TypeError):
        execute_guarded_fallback(**arguments)


def test_fallback_execution_empty_prompt():
    arguments = make_fallback_execution_arguments()
    arguments["prompt"] = "   "

    with pytest.raises(ValueError):
        execute_guarded_fallback(**arguments)


def test_fallback_execution_static_mode_blocked(monkeypatch):
    arguments = make_fallback_execution_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    arguments["mode"] = RoutingMode.STATIC

    with pytest.raises(FallbackExecutionError):
        execute_guarded_fallback(**arguments)

    assert requests == []


def test_fallback_execution_disabled_policy(monkeypatch):
    arguments = make_fallback_execution_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    policy = FallbackPolicy()

    arguments["policy"] = policy
    arguments["controller"] = FallbackAttemptController(policy)

    with pytest.raises(FallbackExecutionError):
        execute_guarded_fallback(**arguments)

    assert requests == []

# ============================================================
# Trusted primary failure provenance tests
# ============================================================

from src.model_router import (
    PrimaryFailureProvenance,
    plan_verified_model_fallback,
)


PROVENANCE_TEST_PROMPT = "Investigate database timeout."


def make_primary_provenance(error=None):
    if error is None:
        error = make_fallback_planning_error()

    def guard(prompt):
        raise error

    return PrimaryFailureProvenance(guard), error


def capture_primary_failure(tracker, error):
    with pytest.raises(type(error)) as caught:
        tracker.admission_guard(PROVENANCE_TEST_PROMPT)

    assert caught.value is error


def test_fallback_provenance_genuine_failure():
    tracker, error = make_primary_provenance()

    capture_primary_failure(tracker, error)

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is True


def test_fallback_provenance_uncaptured_failure():
    tracker, error = make_primary_provenance()

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is False


def test_fallback_provenance_matching_metadata_rejected():
    tracker, error = make_primary_provenance()

    capture_primary_failure(tracker, error)

    forged = make_fallback_planning_error()

    assert forged is not error
    assert forged.reason == error.reason
    assert forged.resource_failure == error.resource_failure

    assert tracker.consume(
        forged, PROVENANCE_TEST_PROMPT
    ) is False

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is False


def test_fallback_provenance_prompt_mismatch():
    tracker, error = make_primary_provenance()

    capture_primary_failure(tracker, error)

    assert tracker.consume(
        error, "Different investigation."
    ) is False

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is False


def test_fallback_provenance_replay_rejected():
    tracker, error = make_primary_provenance()

    capture_primary_failure(tracker, error)

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is True

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is False


def test_fallback_provenance_cross_tracker_rejected():
    first, error = make_primary_provenance()
    second, _ = make_primary_provenance()

    capture_primary_failure(first, error)

    assert second.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is False

    assert first.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is True


@pytest.mark.parametrize(
    "error",
    [
        LLMConnectionError("Connection failed."),
        LLMResponseError("Invalid response."),
        LLMContextBudgetError("Context exceeded."),
        TimeoutError("Deadline exceeded."),
        LLMAdmissionError("Unclassified failure."),
        LLMAdmissionError(
            "Insufficient memory.",
            reason="resource_constraint",
            resource_failure="insufficient_free_memory",
        ),
        LLMAdmissionError(
            "Configuration changed.",
            reason="configuration_changed",
        ),
    ],
)
def test_fallback_provenance_nonrecoverable_failure(error):
    tracker, _ = make_primary_provenance(error)

    capture_primary_failure(tracker, error)

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is False


def test_fallback_provenance_success_not_recoverable():
    tracker = PrimaryFailureProvenance(
        lambda prompt: None
    )

    tracker.admission_guard(PROVENANCE_TEST_PROMPT)

    assert tracker.consume(
        make_fallback_planning_error(),
        PROVENANCE_TEST_PROMPT,
    ) is False


def test_fallback_provenance_post_admission_recovery_blocked():
    calls = []
    error = make_fallback_planning_error()

    def guard(prompt):
        calls.append(prompt)

        if len(calls) == 2:
            raise error

    tracker = PrimaryFailureProvenance(guard)

    tracker.admission_guard(PROVENANCE_TEST_PROMPT)

    capture_primary_failure(tracker, error)

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is False

    assert len(calls) == 2


def test_fallback_provenance_pending_failure_reuse():
    tracker, error = make_primary_provenance()

    capture_primary_failure(tracker, error)

    with pytest.raises(FallbackExecutionError):
        tracker.admission_guard(PROVENANCE_TEST_PROMPT)

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is False


def test_fallback_provenance_consumed_tracker_reuse():
    tracker, error = make_primary_provenance()

    capture_primary_failure(tracker, error)

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is True

    with pytest.raises(FallbackExecutionError):
        tracker.admission_guard(PROVENANCE_TEST_PROMPT)


def test_fallback_provenance_invalidation():
    tracker, error = make_primary_provenance()

    capture_primary_failure(tracker, error)

    tracker.invalidate()

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is False

    with pytest.raises(FallbackExecutionError):
        tracker.admission_guard(PROVENANCE_TEST_PROMPT)


def test_fallback_provenance_metadata_mutation():
    tracker, error = make_primary_provenance()

    capture_primary_failure(tracker, error)

    error._resource_failure = "insufficient_free_memory"

    assert tracker.consume(
        error, PROVENANCE_TEST_PROMPT
    ) is False


def test_fallback_provenance_concurrent_consumption():
    from concurrent.futures import ThreadPoolExecutor

    tracker, error = make_primary_provenance()

    capture_primary_failure(tracker, error)

    def consume(_):
        return tracker.consume(
            error, PROVENANCE_TEST_PROMPT
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(consume, range(8)))

    assert results.count(True) == 1
    assert results.count(False) == 7


@pytest.mark.parametrize("guard", [None, True, {}, "guard"])
def test_fallback_provenance_invalid_guard(guard):
    with pytest.raises(TypeError):
        PrimaryFailureProvenance(guard)


@pytest.mark.parametrize("prompt", [None, True, 123, []])
def test_fallback_provenance_invalid_prompt(prompt):
    tracker, _ = make_primary_provenance()

    with pytest.raises(TypeError):
        tracker.admission_guard(prompt)


@pytest.mark.parametrize("prompt", ["", "   "])
def test_fallback_provenance_empty_prompt(prompt):
    tracker, _ = make_primary_provenance()

    with pytest.raises(ValueError):
        tracker.admission_guard(prompt)


def test_fallback_provenance_invalid_error():
    tracker, _ = make_primary_provenance()

    with pytest.raises(TypeError):
        tracker.consume(
            "fake error", PROVENANCE_TEST_PROMPT
        )


def make_verified_planning_arguments():
    tracker, error = make_primary_provenance()

    capture_primary_failure(tracker, error)

    return {
        "provenance": tracker,
        "request": RoutingRequest(
            agent=AgentType.DIAGNOSIS
        ),
        "primary_model": "qwen2.5:1.5b",
        "mode": RoutingMode.EXPERIMENTAL,
        "policy": FallbackPolicy(enabled=True),
        "error": error,
        "prompt": PROVENANCE_TEST_PROMPT,
    }


def test_fallback_provenance_verified_planning():
    arguments = make_verified_planning_arguments()

    plan = plan_verified_model_fallback(**arguments)

    assert plan.candidate_selected is True
    assert plan.candidate_model == "qwen2.5:3b"
    assert plan.production_approved is False


def test_fallback_provenance_verified_planning_replay():
    arguments = make_verified_planning_arguments()

    plan_verified_model_fallback(**arguments)

    with pytest.raises(FallbackExecutionError):
        plan_verified_model_fallback(**arguments)


def test_fallback_provenance_verified_planning_forgery():
    arguments = make_verified_planning_arguments()

    arguments["error"] = make_fallback_planning_error()

    with pytest.raises(FallbackExecutionError):
        plan_verified_model_fallback(**arguments)


def test_fallback_provenance_verified_planning_disabled():
    arguments = make_verified_planning_arguments()
    arguments["policy"] = FallbackPolicy()

    plan = plan_verified_model_fallback(**arguments)

    assert plan.candidate_selected is False
    assert plan.reason is FallbackPlanReason.FALLBACK_DISABLED


def test_fallback_provenance_verified_planning_static():
    arguments = make_verified_planning_arguments()
    arguments["mode"] = RoutingMode.STATIC

    plan = plan_verified_model_fallback(**arguments)

    assert plan.candidate_selected is False


def test_fallback_provenance_verified_planning_attempt_limit():
    arguments = make_verified_planning_arguments()
    arguments["attempts_used"] = 1

    plan = plan_verified_model_fallback(**arguments)

    assert plan.reason is FallbackPlanReason.ATTEMPT_LIMIT_REACHED


def test_fallback_provenance_invalid_tracker():
    arguments = make_verified_planning_arguments()
    arguments["provenance"] = None

    with pytest.raises(TypeError):
        plan_verified_model_fallback(**arguments)


def test_fallback_provenance_no_inference(monkeypatch):
    from src.llm_client import OllamaClient

    def prohibited(*args, **kwargs):
        pytest.fail("Provenance validation attempted inference.")

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        prohibited,
    )
    monkeypatch.setattr(OllamaClient, "_request", prohibited)

    arguments = make_verified_planning_arguments()

    assert plan_verified_model_fallback(
        **arguments
    ).candidate_selected is True

# ============================================================
# Verified recovery execution boundary tests
# ============================================================

from src.model_router import execute_verified_recovery


def make_verified_recovery_arguments():
    arguments = make_fallback_execution_arguments()

    tracker, error = make_primary_provenance()

    capture_primary_failure(tracker, error)

    from src.llm_client import OllamaClient

    arguments["primary_client"] = OllamaClient(
        model="qwen2.5:1.5b",
        num_ctx=8192,
        num_predict=768,
        timeout=120,
        admission_guard=tracker.admission_guard,
    )

    arguments.pop("plan")

    arguments.update({
        "provenance": tracker,
        "request": RoutingRequest(
            agent=AgentType.DIAGNOSIS
        ),
        "error": error,
        "prompt": PROVENANCE_TEST_PROMPT,
    })

    return arguments


def test_verified_recovery_success(monkeypatch):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    result = execute_verified_recovery(**arguments)

    assert result.answer == "Validated diagnosis."
    assert len(requests) == 1
    assert requests[0]["payload"]["model"] == "qwen2.5:3b"
    assert requests[0]["payload"]["prompt"] == arguments["prompt"]

    assert (
        arguments["controller"].status
        is FallbackExecutionStatus.SUCCEEDED
    )


def test_verified_recovery_forged_failure(monkeypatch):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    arguments["error"] = make_fallback_planning_error()

    with pytest.raises(FallbackExecutionError):
        execute_verified_recovery(**arguments)

    assert requests == []
    assert arguments["controller"].attempts_used == 0


def test_verified_recovery_prompt_substitution(monkeypatch):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    arguments["prompt"] = "Different investigation."

    with pytest.raises(FallbackExecutionError):
        execute_verified_recovery(**arguments)

    assert requests == []


def test_verified_recovery_guard_mismatch(monkeypatch):
    from src.llm_client import OllamaClient

    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    arguments["primary_client"] = OllamaClient(
        model="qwen2.5:1.5b",
        admission_guard=lambda prompt: None,
    )

    with pytest.raises(
        FallbackExecutionError,
        match="provenance mismatch",
    ):
        execute_verified_recovery(**arguments)

    assert requests == []


def test_verified_recovery_cross_tracker(monkeypatch):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    tracker, error = make_primary_provenance()
    capture_primary_failure(tracker, error)

    arguments["provenance"] = tracker
    arguments["error"] = error

    with pytest.raises(FallbackExecutionError):
        execute_verified_recovery(**arguments)

    assert requests == []


def test_verified_recovery_replay(monkeypatch):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    execute_verified_recovery(**arguments)

    with pytest.raises(FallbackExecutionError):
        execute_verified_recovery(**arguments)

    arguments["controller"] = FallbackAttemptController(
        arguments["policy"]
    )

    with pytest.raises(FallbackExecutionError):
        execute_verified_recovery(**arguments)

    assert len(requests) == 1


def test_verified_recovery_rejected_snapshot_replay(monkeypatch):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    arguments["snapshot_provider"] = (
        lambda: make_fallback_eligibility_snapshot(
            memory_free=24
        )
    )

    with pytest.raises(LLMAdmissionError):
        execute_verified_recovery(**arguments)

    assert arguments["controller"].attempts_used == 0

    arguments["snapshot_provider"] = (
        make_fallback_eligibility_snapshot
    )

    with pytest.raises(FallbackExecutionError):
        execute_verified_recovery(**arguments)

    assert requests == []


def test_verified_recovery_disabled_policy(monkeypatch):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    policy = FallbackPolicy()

    arguments["policy"] = policy
    arguments["controller"] = FallbackAttemptController(policy)

    with pytest.raises(FallbackExecutionError):
        execute_verified_recovery(**arguments)

    assert requests == []


def test_verified_recovery_static_mode(monkeypatch):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    arguments["mode"] = RoutingMode.STATIC

    with pytest.raises(FallbackExecutionError):
        execute_verified_recovery(**arguments)

    assert requests == []


@pytest.mark.parametrize(
    "agent",
    [AgentType.EVIDENCE, AgentType.REMEDIATION],
)
def test_verified_recovery_unregistered_agent(
    monkeypatch,
    agent,
):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    arguments["request"] = RoutingRequest(agent=agent)

    with pytest.raises(FallbackExecutionError):
        execute_verified_recovery(**arguments)

    assert requests == []


def test_verified_recovery_expired_deadline(monkeypatch):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    token = execution_deadline.set(
        resource_time.monotonic() - 1
    )

    try:
        with pytest.raises(TimeoutError):
            execute_verified_recovery(**arguments)

        assert requests == []
        assert arguments["controller"].attempts_used == 0
    finally:
        execution_deadline.reset(token)


def test_verified_recovery_shared_deadline(monkeypatch):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    deadline = resource_time.monotonic() + 60
    token = execution_deadline.set(deadline)

    try:
        execute_verified_recovery(**arguments)

        assert execution_deadline.get() == deadline
        assert 0 < requests[0]["timeout"] <= 60
    finally:
        execution_deadline.reset(token)


def test_verified_recovery_insufficient_resident_context(
    monkeypatch,
):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    resident = resource_replace(
        make_classification_loaded_model("qwen2.5:3b"),
        context_length=4096,
    )

    arguments["snapshot_provider"] = (
        lambda: make_fallback_eligibility_snapshot(
            loaded_models=(resident,),
        )
    )

    with pytest.raises(LLMAdmissionError) as caught:
        execute_verified_recovery(**arguments)

    assert caught.value.reason == (
        "fallback_resident_context_insufficient"
    )

    assert requests == []
    assert arguments["controller"].attempts_used == 0


def test_verified_recovery_resident_context_changed(
    monkeypatch,
):
    arguments = make_verified_recovery_arguments()
    requests = mock_fallback_execution_transport(monkeypatch)

    resident = resource_replace(
        make_classification_loaded_model("qwen2.5:3b"),
        context_length=4096,
    )

    calls = []

    def provider():
        calls.append(True)

        if len(calls) == 1:
            return make_fallback_eligibility_snapshot()

        return make_fallback_eligibility_snapshot(
            loaded_models=(resident,),
        )

    arguments["snapshot_provider"] = provider

    with pytest.raises(LLMAdmissionError):
        execute_verified_recovery(**arguments)

    assert len(calls) == 2
    assert requests == []
    assert arguments["controller"].attempts_used == 1

    assert (
        arguments["controller"].status
        is FallbackExecutionStatus.FAILED
    )


def test_verified_recovery_transport_failure(monkeypatch):
    from urllib.error import URLError

    arguments = make_verified_recovery_arguments()

    requests = mock_fallback_execution_transport(
        monkeypatch,
        error=URLError("Connection failed."),
    )

    with pytest.raises(LLMConnectionError):
        execute_verified_recovery(**arguments)

    assert len(requests) == 1

    assert (
        arguments["controller"].status
        is FallbackExecutionStatus.FAILED
    )


def test_verified_recovery_invalid_response(monkeypatch):
    arguments = make_verified_recovery_arguments()

    requests = mock_fallback_execution_transport(
        monkeypatch,
        answer=None,
    )

    with pytest.raises(LLMResponseError):
        execute_verified_recovery(**arguments)

    assert len(requests) == 1

    assert (
        arguments["controller"].status
        is FallbackExecutionStatus.FAILED
    )


def test_verified_recovery_no_discovery_for_forgery(
    monkeypatch,
):
    arguments = make_verified_recovery_arguments()

    def prohibited():
        pytest.fail("Unverified failure triggered discovery.")

    arguments["snapshot_provider"] = prohibited
    arguments["error"] = make_fallback_planning_error()

    with pytest.raises(FallbackExecutionError):
        execute_verified_recovery(**arguments)


@pytest.mark.parametrize(
    "overrides",
    [
        {"provenance": None},
        {"request": None},
        {"mode": "experimental"},
        {"policy": True},
        {"primary_client": None},
        {"snapshot_provider": None},
        {"controller": None},
        {"error": "failure"},
        {"prompt": None},
        {"response_schema": dict},
    ],
)
def test_verified_recovery_invalid_inputs(overrides):
    arguments = make_verified_recovery_arguments()
    arguments.update(overrides)

    with pytest.raises(TypeError):
        execute_verified_recovery(**arguments)


def test_verified_recovery_empty_prompt():
    arguments = make_verified_recovery_arguments()
    arguments["prompt"] = "   "

    with pytest.raises(ValueError):
        execute_verified_recovery(**arguments)


def test_verified_recovery_policy_mismatch():
    arguments = make_verified_recovery_arguments()
    arguments["policy"] = FallbackPolicy(enabled=True)

    with pytest.raises(FallbackExecutionError):
        execute_verified_recovery(**arguments)

# Structured fallback execution observability tests

def get_fallback_observability_records(caplog):
    return [
        record for record in caplog.records
        if hasattr(record, "fallback_event")
    ]


@pytest.mark.parametrize(
    "scenario,expected_outcome,expected_attempts",
    [
        ("success", "succeeded", 1),
        ("transport_failure", "failed", 1),
        ("low_memory", "blocked", 0),
        ("expired_deadline", "deadline_exceeded", 0),
        ("private_exception", "blocked", 0),
    ],
)
def test_fallback_observability_outcomes(
    monkeypatch,
    caplog,
    scenario,
    expected_outcome,
    expected_attempts,
):
    import logging
    import time
    from dataclasses import replace
    from urllib.error import URLError
    from src.execution_budget import execution_deadline
    from src.llm_client import (
        LLMAdmissionError,
        LLMConnectionError,
    )
    from src.model_router import execute_guarded_fallback

    arguments = make_fallback_execution_arguments()

    secret = "SYNTHETIC_PRIVATE_EXCEPTION_84923"

    expected_error = None
    transport_error = None

    if scenario == "transport_failure":
        transport_error = URLError(secret)
        expected_error = LLMConnectionError

    elif scenario == "low_memory":
        snapshot = make_fallback_eligibility_snapshot()

        blocked_snapshot = replace(
            snapshot,
            memory_free_percent=24,
        )

        assert blocked_snapshot.memory_free_percent == 24

        arguments["snapshot_provider"] = (
            lambda: blocked_snapshot
        )

        expected_error = LLMAdmissionError

    elif scenario == "expired_deadline":
        expected_error = TimeoutError

    elif scenario == "private_exception":
        def provider():
            raise RuntimeError(secret)

        arguments["snapshot_provider"] = provider
        expected_error = RuntimeError

    requests = mock_fallback_execution_transport(
        monkeypatch,
        error=transport_error,
    )

    token = execution_deadline.set(
        time.monotonic() - 1
        if scenario == "expired_deadline"
        else time.monotonic() + 60
    )

    try:
        with caplog.at_level(logging.INFO):
            if expected_error is None:
                result = execute_guarded_fallback(
                    **arguments
                )

                assert result is not None

            else:
                with pytest.raises(expected_error):
                    execute_guarded_fallback(**arguments)

    finally:
        execution_deadline.reset(token)

    records = get_fallback_observability_records(caplog)

    assert len(records) == 2

    assert records[0].fallback_event == "started"
    assert records[0].fallback_outcome == "pending"
    assert records[0].fallback_attempts_used == 0

    assert records[1].fallback_event == "finished"
    assert records[1].fallback_outcome == expected_outcome
    assert records[1].fallback_attempts_used == expected_attempts
    assert records[1].fallback_duration_ms >= 0

    assert len(requests) == expected_attempts

    for record in records:
        assert secret not in str(vars(record))


def test_fallback_observability_sensitive_data_excluded(
    monkeypatch,
    caplog,
):
    import logging
    from src.model_router import execute_guarded_fallback

    arguments = make_fallback_execution_arguments()

    sensitive_prompt = "SYNTHETIC_PRIVATE_PROMPT_84921"
    sensitive_answer = "SYNTHETIC_PRIVATE_RESPONSE_84922"

    arguments["prompt"] = sensitive_prompt

    mock_fallback_execution_transport(
        monkeypatch,
        answer=sensitive_answer,
    )

    with caplog.at_level(logging.INFO):
        execute_guarded_fallback(**arguments)

    records = get_fallback_observability_records(caplog)

    assert len(records) == 2

    for record in records:
        content = str(vars(record))

        assert sensitive_prompt not in content
        assert sensitive_answer not in content


@pytest.mark.parametrize(
    "event,outcome,attempts",
    [
        ("unknown", "pending", 0),
        ("started", "unknown", 0),
        ("started", "pending", -1),
        ("finished", "succeeded", 2),
    ],
)
def test_fallback_observability_invalid_log_metadata(
    event,
    outcome,
    attempts,
):
    from src.model_router import _log_fallback_execution

    with pytest.raises(ValueError):
        _log_fallback_execution(
            event=event,
            outcome=outcome,
            attempts_used=attempts,
            duration_ms=0.0,
        )


def test_fallback_observability_boolean_attempt_rejected():
    from src.model_router import _log_fallback_execution

    with pytest.raises(TypeError):
        _log_fallback_execution(
            event="started",
            outcome="pending",
            attempts_used=True,
            duration_ms=0.0,
        )


@pytest.mark.parametrize(
    "duration",
    [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "private-duration",
    ],
)
def test_fallback_observability_invalid_duration(duration):
    from src.model_router import _log_fallback_execution

    with pytest.raises(ValueError):
        _log_fallback_execution(
            event="finished",
            outcome="succeeded",
            attempts_used=1,
            duration_ms=duration,
        )


def test_fallback_observability_signature_preserved():
    import inspect
    from src.model_router import execute_guarded_fallback

    assert hasattr(
        execute_guarded_fallback,
        "__wrapped__",
    )

    assert (
        inspect.signature(execute_guarded_fallback)
        == inspect.signature(
            execute_guarded_fallback.__wrapped__
        )
    )

# Fallback request correlation tests

def test_fallback_metadata_logging(
    monkeypatch,
    caplog,
):
    import logging
    from src.model_router import execute_guarded_fallback

    arguments = make_fallback_execution_arguments()

    arguments.update({
        "agent_name": "diagnosis_agent",
        "request_id": "incident-request-001",
    })

    requests = mock_fallback_execution_transport(
        monkeypatch
    )

    with caplog.at_level(logging.INFO):
        execute_guarded_fallback(**arguments)

    records = get_fallback_observability_records(caplog)

    assert len(records) == 2

    for record in records:
        assert record.fallback_agent_name == "diagnosis_agent"
        assert record.fallback_request_id == "incident-request-001"
        assert record.fallback_primary_model == "qwen2.5:1.5b"
        assert record.fallback_candidate_model == "qwen2.5:3b"

    assert len(requests) == 1


def test_fallback_metadata_inference_propagation(
    monkeypatch,
):
    from src.llm_client import OllamaClient
    from src.model_router import execute_guarded_fallback

    arguments = make_fallback_execution_arguments()

    arguments.update({
        "agent_name": "diagnosis_agent",
        "request_id": "incident-request-002",
    })

    captured = []

    original_generate = OllamaClient.generate_structured

    def capture(
        self,
        prompt,
        response_schema,
        agent_name="unknown",
        request_id=None,
    ):
        captured.append((
            self.model,
            agent_name,
            request_id,
        ))

        return original_generate(
            self,
            prompt,
            response_schema,
            agent_name=agent_name,
            request_id=request_id,
        )

    monkeypatch.setattr(
        OllamaClient,
        "generate_structured",
        capture,
    )

    requests = mock_fallback_execution_transport(
        monkeypatch
    )

    execute_guarded_fallback(**arguments)

    assert captured == [
        (
            "qwen2.5:3b",
            "diagnosis_agent",
            "incident-request-002",
        )
    ]

    assert len(requests) == 1


def test_fallback_metadata_verified_recovery(
    monkeypatch,
    caplog,
):
    import logging
    from src.model_router import execute_verified_recovery

    arguments = make_verified_recovery_arguments()

    arguments.update({
        "agent_name": "diagnosis_agent",
        "request_id": "verified-request-003",
    })

    requests = mock_fallback_execution_transport(
        monkeypatch
    )

    with caplog.at_level(logging.INFO):
        execute_verified_recovery(**arguments)

    records = get_fallback_observability_records(caplog)

    assert len(records) == 2

    assert all(
        record.fallback_request_id == "verified-request-003"
        for record in records
    )

    assert len(requests) == 1


@pytest.mark.parametrize(
    "request_id",
    [
        "",
        " ",
        "request with spaces",
        "request\\nforged-event",
        "request\\rforged-event",
        "request\\tforged-event",
        "request|forged-event",
        "x" * 129,
        123,
        True,
    ],
)
def test_fallback_metadata_invalid_request_rejected(
    monkeypatch,
    caplog,
    request_id,
):
    from src.model_router import execute_guarded_fallback

    arguments = make_fallback_execution_arguments()
    arguments["request_id"] = request_id

    requests = mock_fallback_execution_transport(
        monkeypatch
    )

    with pytest.raises(
        ValueError,
        match="Invalid fallback request ID",
    ):
        execute_guarded_fallback(**arguments)

    assert requests == []
    assert arguments["controller"].attempts_used == 0
    assert get_fallback_observability_records(caplog) == []


@pytest.mark.parametrize(
    "agent_name",
    [
        "evidence_agent",
        "remediation_agent",
        "private-agent-content",
        "diagnosis\\nforged-event",
        None,
    ],
)
def test_fallback_metadata_invalid_agent_rejected(
    monkeypatch,
    agent_name,
):
    from src.model_router import execute_guarded_fallback

    arguments = make_fallback_execution_arguments()
    arguments["agent_name"] = agent_name

    requests = mock_fallback_execution_transport(
        monkeypatch
    )

    with pytest.raises(
        ValueError,
        match="Invalid fallback agent name",
    ):
        execute_guarded_fallback(**arguments)

    assert requests == []
    assert arguments["controller"].attempts_used == 0


def test_fallback_metadata_optional_request_id(
    monkeypatch,
    caplog,
):
    import logging
    from src.model_router import execute_guarded_fallback

    arguments = make_fallback_execution_arguments()

    requests = mock_fallback_execution_transport(
        monkeypatch
    )

    with caplog.at_level(logging.INFO):
        execute_guarded_fallback(**arguments)

    records = get_fallback_observability_records(caplog)

    assert len(records) == 2

    assert all(
        record.fallback_request_id is None
        for record in records
    )

    assert len(requests) == 1


@pytest.mark.parametrize(
    "field",
    ["primary_model", "fallback_model"],
)
def test_fallback_metadata_unknown_model_rejected(field):
    from src.model_router import _log_fallback_execution

    arguments = {
        "event": "started",
        "outcome": "pending",
        "attempts_used": 0,
        "duration_ms": 0.0,
        field: "private-model-content",
    }

    with pytest.raises(
        ValueError,
        match="Invalid fallback log model",
    ):
        _log_fallback_execution(**arguments)

# Thread-safe fallback execution metrics tests

def test_fallback_metrics_initial_snapshot():
    from src.model_router import FallbackExecutionMetrics

    metrics = FallbackExecutionMetrics()
    snapshot = metrics.snapshot()

    assert snapshot["execution_requests"] == 0
    assert snapshot["active_executions"] == 0
    assert snapshot["completed_executions"] == 0
    assert snapshot["successful_executions"] == 0
    assert snapshot["failed_executions"] == 0
    assert snapshot["blocked_executions"] == 0
    assert snapshot["deadline_exceeded"] == 0
    assert snapshot["success_rate"] == 0.0
    assert snapshot["average_duration_ms"] == 0.0
    assert snapshot["production_approved"] is False


def test_fallback_metrics_active_execution():
    from src.model_router import FallbackExecutionMetrics

    metrics = FallbackExecutionMetrics()
    metrics.start()

    snapshot = metrics.snapshot()

    assert snapshot["execution_requests"] == 1
    assert snapshot["active_executions"] == 1
    assert snapshot["completed_executions"] == 0

    metrics.finish("succeeded", 10.0)

    assert metrics.snapshot()["active_executions"] == 0


@pytest.mark.parametrize(
    "outcome,field",
    [
        ("succeeded", "successful_executions"),
        ("failed", "failed_executions"),
        ("blocked", "blocked_executions"),
        ("deadline_exceeded", "deadline_exceeded"),
    ],
)
def test_fallback_metrics_outcome_tracking(outcome, field):
    from src.model_router import FallbackExecutionMetrics

    metrics = FallbackExecutionMetrics()

    metrics.start()
    metrics.finish(outcome, 12.5)

    snapshot = metrics.snapshot()

    assert snapshot[field] == 1
    assert snapshot["completed_executions"] == 1
    assert snapshot["active_executions"] == 0
    assert snapshot["total_duration_ms"] == 12.5
    assert snapshot["average_duration_ms"] == 12.5


def test_fallback_metrics_aggregate_calculation():
    from src.model_router import FallbackExecutionMetrics

    metrics = FallbackExecutionMetrics()

    executions = [
        ("succeeded", 10.0),
        ("succeeded", 20.0),
        ("failed", 30.0),
        ("blocked", 40.0),
    ]

    for outcome, duration in executions:
        metrics.start()
        metrics.finish(outcome, duration)

    snapshot = metrics.snapshot()

    assert snapshot["execution_requests"] == 4
    assert snapshot["completed_executions"] == 4
    assert snapshot["successful_executions"] == 2
    assert snapshot["failed_executions"] == 1
    assert snapshot["blocked_executions"] == 1
    assert snapshot["success_rate"] == 0.5
    assert snapshot["total_duration_ms"] == 100.0
    assert snapshot["average_duration_ms"] == 25.0


def test_fallback_metrics_snapshot_isolation():
    from src.model_router import FallbackExecutionMetrics

    metrics = FallbackExecutionMetrics()

    snapshot = metrics.snapshot()
    snapshot["execution_requests"] = 999
    snapshot["production_approved"] = True

    current = metrics.snapshot()

    assert current["execution_requests"] == 0
    assert current["production_approved"] is False


def test_fallback_metrics_instance_isolation():
    from src.model_router import FallbackExecutionMetrics

    first = FallbackExecutionMetrics()
    second = FallbackExecutionMetrics()

    first.start()
    first.finish("succeeded", 10.0)

    assert first.snapshot()["execution_requests"] == 1
    assert second.snapshot()["execution_requests"] == 0


def test_fallback_metrics_finish_without_start():
    from src.model_router import FallbackExecutionMetrics

    metrics = FallbackExecutionMetrics()

    with pytest.raises(RuntimeError):
        metrics.finish("succeeded", 10.0)

    assert metrics.snapshot()["completed_executions"] == 0


@pytest.mark.parametrize(
    "outcome",
    ["unknown", "pending", "", None, True, []],
)
def test_fallback_metrics_invalid_outcome(outcome):
    from src.model_router import FallbackExecutionMetrics

    metrics = FallbackExecutionMetrics()
    metrics.start()

    before = metrics.snapshot()

    with pytest.raises(ValueError):
        metrics.finish(outcome, 10.0)

    assert metrics.snapshot() == before


@pytest.mark.parametrize(
    "duration",
    [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "invalid-duration",
    ],
)
def test_fallback_metrics_invalid_duration(duration):
    from src.model_router import FallbackExecutionMetrics

    metrics = FallbackExecutionMetrics()
    metrics.start()

    before = metrics.snapshot()

    with pytest.raises(ValueError):
        metrics.finish("succeeded", duration)

    assert metrics.snapshot() == before


def test_fallback_metrics_concurrent_updates():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from src.model_router import FallbackExecutionMetrics

    metrics = FallbackExecutionMetrics()

    barrier = Barrier(8)

    def worker(index):
        barrier.wait(timeout=10)

        outcome = (
            "succeeded" if index % 2 == 0
            else "blocked"
        )

        for _ in range(100):
            metrics.start()
            metrics.finish(outcome, 1.0)

            snapshot = metrics.snapshot()

            assert (
                snapshot["execution_requests"]
                == snapshot["completed_executions"]
                + snapshot["active_executions"]
            )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(worker, range(8)))

    snapshot = metrics.snapshot()

    assert snapshot["execution_requests"] == 800
    assert snapshot["completed_executions"] == 800
    assert snapshot["active_executions"] == 0
    assert snapshot["successful_executions"] == 400
    assert snapshot["blocked_executions"] == 400
    assert snapshot["success_rate"] == 0.5
    assert snapshot["average_duration_ms"] == 1.0


@pytest.mark.parametrize(
    "scenario,field",
    [
        ("success", "successful_executions"),
        ("transport_failure", "failed_executions"),
        ("low_memory", "blocked_executions"),
        ("expired_deadline", "deadline_exceeded"),
    ],
)
def test_fallback_metrics_execution_integration(
    monkeypatch,
    scenario,
    field,
):
    import time
    from dataclasses import replace
    from urllib.error import URLError
    import src.model_router as model_router
    from src.execution_budget import execution_deadline
    from src.llm_client import (
        LLMAdmissionError,
        LLMConnectionError,
    )

    collector = model_router.FallbackExecutionMetrics()

    monkeypatch.setattr(
        model_router,
        "_fallback_execution_metrics",
        collector,
    )

    arguments = make_fallback_execution_arguments()

    expected_error = None
    transport_error = None

    if scenario == "transport_failure":
        transport_error = URLError("Synthetic failure.")
        expected_error = LLMConnectionError

    elif scenario == "low_memory":
        snapshot = replace(
            make_fallback_eligibility_snapshot(),
            memory_free_percent=24,
        )

        arguments["snapshot_provider"] = lambda: snapshot
        expected_error = LLMAdmissionError

    elif scenario == "expired_deadline":
        expected_error = TimeoutError

    requests = mock_fallback_execution_transport(
        monkeypatch,
        error=transport_error,
    )

    token = execution_deadline.set(
        time.monotonic() - 1
        if scenario == "expired_deadline"
        else time.monotonic() + 60
    )

    try:
        if expected_error is None:
            model_router.execute_guarded_fallback(
                **arguments
            )
        else:
            with pytest.raises(expected_error):
                model_router.execute_guarded_fallback(
                    **arguments
                )
    finally:
        execution_deadline.reset(token)

    snapshot = (
        model_router.get_fallback_execution_metrics()
    )

    assert snapshot["execution_requests"] == 1
    assert snapshot["completed_executions"] == 1
    assert snapshot["active_executions"] == 0
    assert snapshot[field] == 1
    assert snapshot["average_duration_ms"] >= 0

    expected_requests = (
        1 if scenario in {
            "success",
            "transport_failure",
        } else 0
    )

    assert len(requests) == expected_requests


def test_fallback_metrics_sensitive_metadata_excluded(
    monkeypatch,
):
    import src.model_router as model_router

    collector = model_router.FallbackExecutionMetrics()

    monkeypatch.setattr(
        model_router,
        "_fallback_execution_metrics",
        collector,
    )

    arguments = make_fallback_execution_arguments()

    arguments["prompt"] = "PRIVATE_PROMPT_84931"
    arguments["request_id"] = "private-request-84932"

    mock_fallback_execution_transport(
        monkeypatch,
        answer="PRIVATE_RESPONSE_84933",
    )

    model_router.execute_guarded_fallback(**arguments)

    snapshot = model_router.get_fallback_execution_metrics()

    serialized = str(snapshot)

    assert "PRIVATE_PROMPT_84931" not in serialized
    assert "private-request-84932" not in serialized
    assert "PRIVATE_RESPONSE_84933" not in serialized

    assert snapshot["successful_executions"] == 1

# Recovery observability security and resilience

@pytest.mark.parametrize(
    "failure_event",
    ["started", "finished", "both"],
)
def test_fallback_security_logging_failure_isolated(
    monkeypatch,
    failure_event,
):
    import src.model_router as mr

    arguments = make_fallback_execution_arguments()
    collector = mr.FallbackExecutionMetrics()

    monkeypatch.setattr(
        mr, "_fallback_execution_metrics", collector
    )

    original_logger = mr._log_fallback_execution
    events = []

    def failing_logger(**kwargs):
        event = kwargs["event"]
        events.append(event)

        if failure_event in {event, "both"}:
            raise RuntimeError("PRIVATE_MONITORING_FAILURE")

        return original_logger(**kwargs)

    monkeypatch.setattr(
        mr, "_log_fallback_execution", failing_logger
    )

    requests = mock_fallback_execution_transport(
        monkeypatch
    )

    result = mr.execute_guarded_fallback(**arguments)

    assert result is not None
    assert len(requests) == 1
    assert events == ["started", "finished"]
    assert arguments["controller"].attempts_used == 1

    snapshot = collector.snapshot()

    assert snapshot["successful_executions"] == 1
    assert snapshot["active_executions"] == 0


@pytest.mark.parametrize(
    "scenario",
    [
        "low_memory",
        "transport_failure",
        "expired_deadline",
        "original_exception",
    ],
)
def test_fallback_security_execution_failure_preserved(
    monkeypatch,
    scenario,
):
    import time
    from dataclasses import replace
    from urllib.error import URLError
    import src.model_router as mr
    from src.execution_budget import execution_deadline
    from src.llm_client import (
        LLMAdmissionError,
        LLMConnectionError,
    )

    arguments = make_fallback_execution_arguments()
    collector = mr.FallbackExecutionMetrics()

    monkeypatch.setattr(
        mr, "_fallback_execution_metrics", collector
    )

    def failing_logger(**kwargs):
        raise RuntimeError("PRIVATE_MONITORING_FAILURE")

    monkeypatch.setattr(
        mr, "_log_fallback_execution", failing_logger
    )

    transport_error = None
    original_error = None
    expected_attempts = 0

    if scenario == "low_memory":
        snapshot = replace(
            make_fallback_eligibility_snapshot(),
            memory_free_percent=24,
        )

        arguments["snapshot_provider"] = lambda: snapshot
        expected_error = LLMAdmissionError
        outcome_field = "blocked_executions"

    elif scenario == "transport_failure":
        transport_error = URLError("Synthetic failure.")
        expected_error = LLMConnectionError
        expected_attempts = 1
        outcome_field = "failed_executions"

    elif scenario == "expired_deadline":
        expected_error = TimeoutError
        outcome_field = "deadline_exceeded"

    else:
        original_error = RuntimeError(
            "PRIVATE_EXECUTION_FAILURE"
        )

        def failing_provider():
            raise original_error

        arguments["snapshot_provider"] = failing_provider
        expected_error = RuntimeError
        outcome_field = "blocked_executions"

    requests = mock_fallback_execution_transport(
        monkeypatch,
        error=transport_error,
    )

    token = execution_deadline.set(
        time.monotonic() - 1
        if scenario == "expired_deadline"
        else time.monotonic() + 60
    )

    try:
        with pytest.raises(expected_error) as caught:
            mr.execute_guarded_fallback(**arguments)
    finally:
        execution_deadline.reset(token)

    if original_error is not None:
        assert caught.value is original_error

    assert len(requests) == expected_attempts

    assert (
        arguments["controller"].attempts_used
        == expected_attempts
    )

    snapshot = collector.snapshot()

    assert snapshot[outcome_field] == 1
    assert snapshot["active_executions"] == 0


@pytest.mark.parametrize(
    "failure_stage",
    ["start", "finish"],
)
def test_fallback_security_metrics_failure_isolated(
    monkeypatch,
    failure_stage,
):
    import src.model_router as mr

    arguments = make_fallback_execution_arguments()
    calls = []

    class BrokenMetrics:
        def start(self):
            calls.append("start")

            if failure_stage == "start":
                raise RuntimeError("Metrics unavailable.")

        def finish(self, outcome, duration_ms):
            calls.append("finish")

            if failure_stage == "finish":
                raise RuntimeError("Metrics unavailable.")

    monkeypatch.setattr(
        mr, "_fallback_execution_metrics", BrokenMetrics()
    )

    requests = mock_fallback_execution_transport(
        monkeypatch
    )

    result = mr.execute_guarded_fallback(**arguments)

    assert result is not None
    assert len(requests) == 1
    assert arguments["controller"].attempts_used == 1

    assert calls == (
        ["start"]
        if failure_stage == "start"
        else ["start", "finish"]
    )


def test_fallback_security_metrics_preserve_transport_error(
    monkeypatch,
):
    from urllib.error import URLError
    from src.llm_client import LLMConnectionError
    import src.model_router as mr

    arguments = make_fallback_execution_arguments()

    class BrokenMetrics:
        def start(self):
            pass

        def finish(self, outcome, duration_ms):
            raise RuntimeError("Metrics unavailable.")

    monkeypatch.setattr(
        mr, "_fallback_execution_metrics", BrokenMetrics()
    )

    requests = mock_fallback_execution_transport(
        monkeypatch,
        error=URLError("Synthetic failure."),
    )

    with pytest.raises(LLMConnectionError):
        mr.execute_guarded_fallback(**arguments)

    assert len(requests) == 1
    assert arguments["controller"].attempts_used == 1


def test_fallback_security_attempt_limit_preserved(
    monkeypatch,
):
    import src.model_router as mr

    arguments = make_fallback_execution_arguments()

    def failing_logger(**kwargs):
        raise RuntimeError("Monitoring unavailable.")

    monkeypatch.setattr(
        mr, "_log_fallback_execution", failing_logger
    )

    requests = mock_fallback_execution_transport(
        monkeypatch
    )

    mr.execute_guarded_fallback(**arguments)

    with pytest.raises(mr.FallbackExecutionError):
        mr.execute_guarded_fallback(**arguments)

    assert len(requests) == 1
    assert arguments["controller"].attempts_used == 1


def test_fallback_security_invalid_metadata_rejected(
    monkeypatch,
):
    import src.model_router as mr

    arguments = make_fallback_execution_arguments()
    arguments["request_id"] = "request|forged-event"

    def failing_logger(**kwargs):
        raise RuntimeError("Monitoring unavailable.")

    monkeypatch.setattr(
        mr, "_log_fallback_execution", failing_logger
    )

    requests = mock_fallback_execution_transport(
        monkeypatch
    )

    with pytest.raises(
        ValueError,
        match="Invalid fallback request ID",
    ):
        mr.execute_guarded_fallback(**arguments)

    assert requests == []
    assert arguments["controller"].attempts_used == 0


def test_fallback_security_monitoring_exception_excluded(
    monkeypatch,
    caplog,
):
    import logging
    import src.model_router as mr

    arguments = make_fallback_execution_arguments()
    secret = "PRIVATE_MONITORING_EXCEPTION_84944"

    def failing_logger(**kwargs):
        raise RuntimeError(secret)

    monkeypatch.setattr(
        mr, "_log_fallback_execution", failing_logger
    )

    mock_fallback_execution_transport(monkeypatch)

    with caplog.at_level(logging.INFO):
        mr.execute_guarded_fallback(**arguments)

    assert secret not in caplog.text

    for record in caplog.records:
        assert secret not in str(vars(record))


@pytest.mark.parametrize(
    "error_type",
    [KeyboardInterrupt, SystemExit],
)
def test_fallback_security_control_exceptions_propagate(
    error_type,
):
    from src.model_router import _safe_fallback_observation

    def interrupt():
        raise error_type()

    with pytest.raises(error_type):
        _safe_fallback_observation(interrupt)


def test_fallback_security_safe_observation_result():
    from src.model_router import _safe_fallback_observation

    calls = []

    assert _safe_fallback_observation(
        calls.append, 10
    ) is True

    assert calls == [10]

    def failure():
        raise RuntimeError("Monitoring unavailable.")

    assert _safe_fallback_observation(failure) is False
