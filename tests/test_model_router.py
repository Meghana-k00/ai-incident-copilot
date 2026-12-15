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
