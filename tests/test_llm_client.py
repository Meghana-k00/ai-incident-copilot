"""Unit tests for the shared Ollama client."""

import json
import urllib.error

from unittest.mock import MagicMock, patch

import pytest

from src.llm_client import (
    OllamaClient,
    LLMConnectionError,
    LLMResponseError,
    LLMContextBudgetError,
)

from src.agents.schemas import EvidenceAgentOutput


@pytest.fixture
def client():
    return OllamaClient(max_retries=1)


@pytest.fixture
def valid_output():
    return {
        "observations": [
            {
                "evidence_id": "E1",
                "observation": "Database timeout reported.",
                "source_excerpt": "Database timeout",
            }
        ],
        "evidence_gaps": [
            "Database metrics unavailable."
        ],
        "suspicious_instruction_detected": False,
    }


def make_response(payload):
    """Create a mocked HTTP response."""

    response = MagicMock()

    response.__enter__.return_value.read.return_value = (
        json.dumps(payload).encode("utf-8")
    )

    return response


def successful_response(output):
    return make_response({
        "response": json.dumps(output),
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 100,
        "eval_count": 50,
    })


def test_default_configuration():
    client = OllamaClient()

    assert client.model == "qwen2.5:3b"
    assert client.timeout == 120
    assert client.max_retries == 1
    assert client.num_predict == 768


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": ""},
        {"model": " "},
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": True},
        {"max_retries": -1},
        {"max_retries": 3},
        {"max_retries": True},
        {"num_predict": 0},
        {"num_predict": -1},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        OllamaClient(**kwargs)


def test_custom_configuration():
    client = OllamaClient(
        model="custom-model",
        timeout=60,
        max_retries=2,
        num_predict=512,
    )

    assert client.model == "custom-model"
    assert client.timeout == 60
    assert client.max_retries == 2
    assert client.num_predict == 512


def test_valid_structured_generation(
    client, valid_output
):
    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=successful_response(valid_output),
    ) as mocked_request:

        result = client.generate_structured(
            prompt="Analyze the incident.",
            response_schema=EvidenceAgentOutput,
            agent_name="evidence_agent",
        )

    assert isinstance(result, EvidenceAgentOutput)
    assert result.observations[0].evidence_id == "E1"
    assert mocked_request.call_count == 1


def test_request_payload(client, valid_output):
    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=successful_response(valid_output),
    ) as mocked_request:

        client.generate_structured(
            "Analyze the incident.",
            EvidenceAgentOutput,
        )

    request = mocked_request.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))

    assert request.full_url == (
        "http://localhost:11434/api/generate"
    )

    assert request.get_method() == "POST"
    assert payload["model"] == "qwen2.5:3b"
    assert payload["stream"] is False

    assert payload["format"] == (
        EvidenceAgentOutput.model_json_schema()
    )

    assert payload["options"]["temperature"] == 0
    assert payload["options"]["seed"] == 42
    assert payload["options"]["num_predict"] == 768
    assert payload["options"]["num_ctx"] == 8192

    assert mocked_request.call_args.kwargs["timeout"] == 120


@pytest.mark.parametrize("prompt", ["", " ", None])
def test_invalid_prompt(client, prompt):
    with pytest.raises(ValueError):
        client.generate_structured(
            prompt,
            EvidenceAgentOutput,
        )


def test_invalid_response_schema(client):
    with pytest.raises(ValueError):
        client.generate_structured(
            "Analyze the incident.",
            dict,
        )


def test_connection_failure(client):
    with patch(
        "src.llm_client.urllib.request.urlopen",
        side_effect=urllib.error.URLError(
            "Connection refused"
        ),
    ) as mocked_request:

        with pytest.raises(LLMConnectionError):
            client.generate_structured(
                "Analyze the incident.",
                EvidenceAgentOutput,
            )

    assert mocked_request.call_count == 1


def test_timeout_failure(client):
    with patch(
        "src.llm_client.urllib.request.urlopen",
        side_effect=TimeoutError("Request timed out"),
    ) as mocked_request:

        with pytest.raises(LLMConnectionError):
            client.generate_structured(
                "Analyze the incident.",
                EvidenceAgentOutput,
            )

    assert mocked_request.call_count == 1


def test_http_error(client):
    error = urllib.error.HTTPError(
        url="http://localhost:11434/api/generate",
        code=503,
        msg="Service unavailable",
        hdrs=None,
        fp=None,
    )

    with patch(
        "src.llm_client.urllib.request.urlopen",
        side_effect=error,
    ) as mocked_request:

        with pytest.raises(
            LLMConnectionError,
            match="503",
        ):
            client.generate_structured(
                "Analyze the incident.",
                EvidenceAgentOutput,
            )

    assert mocked_request.call_count == 1


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"error": "Generation failed"},
        {"done": False},
        {"done": True, "done_reason": "length"},
        {"done": True, "response": ""},
        {"done": True, "response": None},
        {"done": True, "response": "invalid JSON"},
        {"done": True, "response": "{}"},
    ],
)
def test_invalid_response_rejected(payload):
    client = OllamaClient(max_retries=0)

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=make_response(payload),
    ):

        with pytest.raises(LLMResponseError):
            client.generate_structured(
                "Analyze the incident.",
                EvidenceAgentOutput,
            )


def test_invalid_api_json():
    client = OllamaClient(max_retries=0)

    response = MagicMock()

    response.__enter__.return_value.read.return_value = (
        b"invalid API JSON"
    )

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=response,
    ):

        with pytest.raises(
            LLMResponseError,
            match="invalid API response",
        ):
            client.generate_structured(
                "Analyze the incident.",
                EvidenceAgentOutput,
            )


def test_invalid_utf8_response():
    client = OllamaClient(max_retries=0)

    response = MagicMock()

    response.__enter__.return_value.read.return_value = (
        b"\xff\xfe"
    )

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=response,
    ):

        with pytest.raises(LLMResponseError):
            client.generate_structured(
                "Analyze the incident.",
                EvidenceAgentOutput,
            )


def test_schema_validation_failure(client):
    invalid_output = {
        "observations": [],
        "evidence_gaps": [],
    }

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=successful_response(invalid_output),
    ) as mocked_request:

        with pytest.raises(
            LLMResponseError,
            match="schema validation",
        ):
            client.generate_structured(
                "Analyze the incident.",
                EvidenceAgentOutput,
            )

    assert mocked_request.call_count == 2


def test_retry_recovers_valid_response(
    client, valid_output
):
    invalid_response = make_response({
        "done": True,
        "response": "invalid JSON",
    })

    with patch(
        "src.llm_client.urllib.request.urlopen",
        side_effect=[
            invalid_response,
            successful_response(valid_output),
        ],
    ) as mocked_request:

        result = client.generate_structured(
            "Analyze the incident.",
            EvidenceAgentOutput,
        )

    assert isinstance(result, EvidenceAgentOutput)
    assert mocked_request.call_count == 2


def test_retry_limit_exhausted():
    client = OllamaClient(max_retries=2)

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=make_response({
            "done": True,
            "response": "invalid JSON",
        }),
    ) as mocked_request:

        with pytest.raises(LLMResponseError):
            client.generate_structured(
                "Analyze the incident.",
                EvidenceAgentOutput,
            )

    assert mocked_request.call_count == 3


def test_no_retry_configuration():
    client = OllamaClient(max_retries=0)

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=make_response({
            "done": True,
            "response": "invalid JSON",
        }),
    ) as mocked_request:

        with pytest.raises(LLMResponseError):
            client.generate_structured(
                "Analyze the incident.",
                EvidenceAgentOutput,
            )

    assert mocked_request.call_count == 1


def test_sensitive_prompt_not_logged(
    client, valid_output, caplog
):
    sensitive_prompt = "PRIVATE_TEST_SECRET_123"

    with caplog.at_level("INFO"):
        with patch(
            "src.llm_client.urllib.request.urlopen",
            return_value=successful_response(valid_output),
        ):

            client.generate_structured(
                sensitive_prompt,
                EvidenceAgentOutput,
                agent_name="evidence_agent",
                request_id="test-request-001",
            )

    assert sensitive_prompt not in caplog.text
    assert "evidence_agent" in caplog.text
    assert "test-request-001" in caplog.text
    assert "Agent generation completed" in caplog.text
# ============================================================
# Context Window Configuration Tests
# ============================================================


def test_default_context_window():
    client = OllamaClient()

    assert client.num_ctx == 8192
    assert client.num_predict == 768


def test_custom_context_window():
    client = OllamaClient(
        num_ctx=4096,
        num_predict=512,
    )

    assert client.num_ctx == 4096
    assert client.num_predict == 512


@pytest.mark.parametrize(
    "num_ctx",
    [
        0,
        -1,
        1024,
        32769,
        True,
        8192.0,
        "8192",
        None,
    ],
)
def test_invalid_context_window(num_ctx):
    with pytest.raises(ValueError, match="num_ctx"):
        OllamaClient(num_ctx=num_ctx)


@pytest.mark.parametrize(
    "num_ctx",
    [2048, 32768],
)
def test_context_window_boundaries(num_ctx):
    client = OllamaClient(num_ctx=num_ctx)

    assert client.num_ctx == num_ctx


@pytest.mark.parametrize(
    "num_predict",
    [2048, 4096],
)
def test_output_budget_exceeds_context(num_predict):
    with pytest.raises(
        ValueError,
        match="num_predict must be smaller than num_ctx",
    ):
        OllamaClient(
            num_ctx=2048,
            num_predict=num_predict,
        )


def test_output_budget_below_context():
    client = OllamaClient(
        num_ctx=2048,
        num_predict=2047,
    )

    assert client.num_predict < client.num_ctx

def test_custom_context_request_payload(valid_output):
    client = OllamaClient(
        num_ctx=4096,
        num_predict=512,
    )

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=successful_response(valid_output),
    ) as mocked_request:

        client.generate_structured(
            "Analyze the incident.",
            EvidenceAgentOutput,
        )

    request = mocked_request.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))

    assert payload["options"]["num_ctx"] == 4096
    assert payload["options"]["num_predict"] == 512

@pytest.mark.parametrize(
    "prompt, expected",
    [
        ("", 0),
        ("a", 1),
        ("abc", 3),
        ("Hello world!", 12),
        ("你好", 6),
        ("😀", 4),
    ],
)
def test_conservative_token_estimation(prompt, expected):
    assert (
        OllamaClient.estimate_input_tokens(prompt)
        == expected
    )


@pytest.mark.parametrize(
    "invalid_prompt",
    [None, 123, True, [], {}],
)
def test_token_estimation_rejects_invalid_input(
    invalid_prompt,
):
    with pytest.raises(ValueError, match="string"):
        OllamaClient.estimate_input_tokens(
            invalid_prompt
        )


@pytest.mark.parametrize(
    "num_ctx, num_predict, expected",
    [
        (8192, 768, 6912),
        (4096, 512, 3072),
        (2048, 220, 1316),
        (8192, 220, 7460),
        (2048, 2047, 0),
    ],
)
def test_available_input_token_budget(
    num_ctx, num_predict, expected
):
    client = OllamaClient(
        num_ctx=num_ctx,
        num_predict=num_predict,
    )

    assert client.available_input_tokens() == expected


@pytest.mark.parametrize(
    "size",
    [1, 6911, 6912],
)
def test_context_budget_accepts_valid_prompt(size):
    client = OllamaClient()

    client.validate_context_budget("a" * size)


@pytest.mark.parametrize(
    "size",
    [6913, 13824],
)
def test_context_budget_rejects_oversized_prompt(size):
    client = OllamaClient()

    with pytest.raises(
        LLMContextBudgetError,
        match="exceeds the available context budget",
    ):
        client.validate_context_budget("a" * size)


def test_context_budget_rejects_multibyte_overflow():
    client = OllamaClient()

    prompt = "😀" * 1729

    assert len(prompt) < client.available_input_tokens()

    with pytest.raises(LLMContextBudgetError):
        client.validate_context_budget(prompt)


def test_context_budget_accepts_multibyte_boundary():
    client = OllamaClient()

    prompt = "😀" * 1728

    assert (
        client.estimate_input_tokens(prompt)
        == client.available_input_tokens()
    )

    client.validate_context_budget(prompt)


def test_context_budget_rejects_exhausted_budget():
    client = OllamaClient(
        num_ctx=2048,
        num_predict=2047,
    )

    assert client.available_input_tokens() == 0

    with pytest.raises(LLMContextBudgetError):
        client.validate_context_budget("a")


def test_context_overflow_prevents_model_request():
    client = OllamaClient(max_retries=2)

    prompt = "a" * (
        client.available_input_tokens() + 1
    )

    with patch.object(
        client,
        "_request",
    ) as mocked_request:

        with pytest.raises(LLMContextBudgetError):
            client.generate_structured(
                prompt,
                EvidenceAgentOutput,
            )

        mocked_request.assert_not_called()


def test_context_budget_error_excludes_prompt_content():
    client = OllamaClient()

    secret = "SENSITIVE_TEST_VALUE"

    prompt = secret * 1000

    with pytest.raises(
        LLMContextBudgetError
    ) as exc_info:
        client.validate_context_budget(prompt)

    message = str(exc_info.value)

    assert secret not in message
    assert "Estimated input tokens:" in message
    assert "Available input tokens:" in message

@pytest.mark.parametrize(
    "response",
    [
        '{"answer": "Incomplete',
        '{"answer": "Complete JSON"}',
    ],
)
def test_generation_limit_preserves_metadata(response):
    client = OllamaClient(max_retries=0)

    payload = {
        "done": True,
        "done_reason": "length",
        "response": response,
        "prompt_eval_count": 420,
        "eval_count": 128,
        "total_duration": 4000000000,
        "load_duration": 100000000,
        "prompt_eval_duration": 500000000,
        "eval_duration": 3200000000,
    }

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=make_response(payload),
    ):
        with pytest.raises(
            LLMResponseError,
            match="generation limit",
        ) as captured:
            client.generate_structured(
                "Analyze the incident.",
                EvidenceAgentOutput,
            )

    metadata = captured.value.generation_metadata

    assert metadata == {
        "prompt_eval_count": 420,
        "eval_count": 128,
        "total_duration": 4000000000,
        "load_duration": 100000000,
        "prompt_eval_duration": 500000000,
        "eval_duration": 3200000000,
        "done_reason": "length",
    }

    assert "response" not in metadata


def test_generation_limit_missing_metadata():
    client = OllamaClient(max_retries=0)

    payload = {
        "done": True,
        "done_reason": "length",
    }

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=make_response(payload),
    ):
        with pytest.raises(
            LLMResponseError,
            match="generation limit",
        ) as captured:
            client.generate_structured(
                "Analyze the incident.",
                EvidenceAgentOutput,
            )

    metadata = captured.value.generation_metadata

    assert metadata["done_reason"] == "length"
    assert metadata["eval_count"] is None
    assert metadata["eval_duration"] is None
    assert "response" not in metadata

from src.llm_client import (
    OllamaClient,
    LLMAdmissionError,
    LLMClientError,
    LLMResponseError,
    LLMConnectionError,
    LLMContextBudgetError,
)

from pydantic import BaseModel


def mock_admission_transport(monkeypatch, client, request):
    import io
    import json
    import urllib.request

    class MockOpener:
        def open(self, http_request, **kwargs):
            payload = json.loads(
                http_request.data.decode("utf-8")
            )

            result = request(
                payload["prompt"],
                AdmissionTestResponse,
            )

            return io.BytesIO(
                json.dumps({
                    "done": True,
                    **result,
                }).encode("utf-8")
            )

    if client.admission_guard is not None:
        monkeypatch.setattr(
            urllib.request,
            "build_opener",
            lambda *args: MockOpener(),
        )
    else:
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            MockOpener().open,
        )


class AdmissionTestResponse(BaseModel):
    answer: str


def test_admission_guard_disabled_by_default():
    client = OllamaClient()

    assert client.admission_guard is None


@pytest.mark.parametrize(
    "guard",
    [True, False, 1, {}, "guard"],
)
def test_client_rejects_invalid_admission_guard(guard):
    with pytest.raises(
        TypeError,
        match="Invalid inference admission guard",
    ):
        OllamaClient(admission_guard=guard)


def test_admission_error_inherits_client_error():
    assert issubclass(
        LLMAdmissionError,
        LLMClientError,
    )

    assert not issubclass(
        LLMAdmissionError,
        LLMResponseError,
    )

    assert not issubclass(
        LLMAdmissionError,
        LLMConnectionError,
    )


def test_admission_guard_initialization_is_lazy():
    def forbidden(prompt):
        pytest.fail("Guard called during initialization.")

    client = OllamaClient(
        admission_guard=forbidden,
    )

    assert client.admission_guard is forbidden


def test_admission_guard_receives_complete_prompt(
    monkeypatch,
):
    events = []

    prompt = (
        "System instructions\n"
        "Incident evidence\n"
        "Historical memory\n"
        "Diagnostic requirements"
    )

    def guard(actual_prompt):
        events.append(("guard", actual_prompt))

    def request(actual_prompt, schema):
        events.append(("request", actual_prompt))

        return {
            "response": '{"answer": "validated"}',
        }

    client = OllamaClient(
        admission_guard=guard,
    )

    mock_admission_transport(
        monkeypatch,
        client,
        request,
    )

    result = client.generate_structured(
        prompt,
        AdmissionTestResponse,
    )

    assert result.answer == "validated"

    assert events == [
        ("guard", prompt),
        ("request", prompt),
    ]


@pytest.mark.parametrize("max_retries", [0, 1, 2])
def test_admission_rejection_never_retries(
    monkeypatch,
    max_retries,
):
    calls = []

    def reject(prompt):
        calls.append(prompt)

        raise LLMAdmissionError(
            "Inference admission rejected."
        )

    def forbidden(*args, **kwargs):
        pytest.fail("Rejected inference reached transport.")

    client = OllamaClient(
        max_retries=max_retries,
        admission_guard=reject,
    )

    mock_admission_transport(
        monkeypatch,
        client,
        forbidden,
    )

    with pytest.raises(LLMAdmissionError):
        client.generate_structured(
            "Complete prompt",
            AdmissionTestResponse,
        )

    assert calls == ["Complete prompt"]


def test_admission_guard_runs_before_every_retry(
    monkeypatch,
):
    events = []
    attempts = []

    def guard(prompt):
        events.append("guard")

    def request(prompt, schema):
        events.append("request")
        attempts.append(prompt)

        if len(attempts) == 1:
            raise LLMResponseError(
                "Invalid model response."
            )

        return {
            "response": '{"answer": "recovered"}',
        }

    client = OllamaClient(
        max_retries=1,
        admission_guard=guard,
    )

    mock_admission_transport(
        monkeypatch,
        client,
        request,
    )

    result = client.generate_structured(
        "Complete prompt",
        AdmissionTestResponse,
    )

    assert result.answer == "recovered"

    assert events == [
        "guard",
        "request",
        "guard",
        "request",
    ]


def test_admission_guard_can_reject_retry(
    monkeypatch,
):
    guard_calls = []
    requests = []

    def guard(prompt):
        guard_calls.append(prompt)

        if len(guard_calls) == 2:
            raise LLMAdmissionError(
                "Runtime conditions changed."
            )

    def request(prompt, schema):
        requests.append(prompt)

        raise LLMResponseError(
            "Invalid model response."
        )

    client = OllamaClient(
        max_retries=2,
        admission_guard=guard,
    )

    mock_admission_transport(
        monkeypatch,
        client,
        request,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="Runtime conditions changed",
    ):
        client.generate_structured(
            "Complete prompt",
            AdmissionTestResponse,
        )

    assert len(guard_calls) == 2
    assert len(requests) == 1


def test_admission_guard_checks_separate_recovery_prompt(
    monkeypatch,
):
    prompts = []

    def guard(prompt):
        prompts.append(prompt)

    def request(prompt, schema):
        return {
            "response": '{"answer": "validated"}',
        }

    client = OllamaClient(
        admission_guard=guard,
    )

    mock_admission_transport(
        monkeypatch,
        client,
        request,
    )

    client.generate_structured(
        "Initial evidence prompt",
        AdmissionTestResponse,
        agent_name="evidence_agent",
    )

    client.generate_structured(
        "Evidence recovery prompt",
        AdmissionTestResponse,
        agent_name="evidence_agent_recovery",
    )

    assert prompts == [
        "Initial evidence prompt",
        "Evidence recovery prompt",
    ]


def test_context_rejection_precedes_admission(
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail("Oversized prompt reached admission.")

    client = OllamaClient(
        admission_guard=forbidden,
    )

    mock_admission_transport(
        monkeypatch,
        client,
        forbidden,
    )

    oversized = "x" * (
        client.available_input_tokens() + 1
    )

    with pytest.raises(LLMContextBudgetError):
        client.generate_structured(
            oversized,
            AdmissionTestResponse,
        )


def test_admission_guard_preserves_legacy_generation(
    monkeypatch,
):
    client = OllamaClient()

    mock_admission_transport(
        monkeypatch,
        client,
        lambda prompt, schema: {
            "response": '{"answer": "legacy"}',
        },
    )

    result = client.generate_structured(
        "Legacy prompt",
        AdmissionTestResponse,
    )

    assert result.answer == "legacy"


def test_admission_guard_propagates_unexpected_failure(
    monkeypatch,
):
    calls = []

    def guard(prompt):
        calls.append(prompt)

        raise RuntimeError(
            "Admission provider unavailable."
        )

    def forbidden(*args, **kwargs):
        pytest.fail("Failed admission reached inference.")

    client = OllamaClient(
        max_retries=2,
        admission_guard=guard,
    )

    mock_admission_transport(
        monkeypatch,
        client,
        forbidden,
    )

    with pytest.raises(
        RuntimeError,
        match="Admission provider unavailable",
    ):
        client.generate_structured(
            "Complete prompt",
            AdmissionTestResponse,
        )

    assert len(calls) == 1


def test_admission_guard_property_cannot_be_replaced():
    guard = lambda prompt: None

    client = OllamaClient(
        admission_guard=guard,
    )

    with pytest.raises(AttributeError):
        client.admission_guard = None

    assert client.admission_guard is guard


def test_direct_request_requires_admission(monkeypatch):
    calls = []

    def guard(prompt):
        calls.append(prompt)

    client = OllamaClient(
        admission_guard=guard,
    )

    mock_admission_transport(
        monkeypatch,
        client,
        lambda prompt, schema: {
            "response": '{"answer": "success"}',
        },
    )

    result = client._request(
        "Direct request prompt",
        AdmissionTestResponse,
    )

    assert result["done"] is True
    assert calls == ["Direct request prompt"]


def test_direct_request_rejection_blocks_transport(monkeypatch):
    def reject(prompt):
        raise LLMAdmissionError("Admission rejected.")

    def forbidden(*args, **kwargs):
        pytest.fail("Rejected request reached transport.")

    client = OllamaClient(
        admission_guard=reject,
    )

    mock_admission_transport(
        monkeypatch,
        client,
        forbidden,
    )

    with pytest.raises(LLMAdmissionError):
        client._request(
            "Direct request prompt",
            AdmissionTestResponse,
        )


def test_guarded_direct_request_preserves_context_budget(
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail("Oversized request passed context validation.")

    client = OllamaClient(
        admission_guard=forbidden,
    )

    mock_admission_transport(
        monkeypatch,
        client,
        forbidden,
    )

    with pytest.raises(LLMContextBudgetError):
        client._request(
            "x" * (client.available_input_tokens() + 1),
            AdmissionTestResponse,
        )


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://example.com:11434",
        "http://localhost:8080",
        "https://localhost:11434",
        "http://127.0.0.1:11434",
    ],
)
def test_guarded_transport_rejects_unverified_endpoint(
    monkeypatch,
    endpoint,
):
    import urllib.request

    def forbidden(*args, **kwargs):
        pytest.fail("Unverified endpoint reached transport.")

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        forbidden,
    )

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        forbidden,
    )

    client = OllamaClient(
        base_url=endpoint,
        admission_guard=lambda prompt: None,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="local endpoint",
    ):
        client.generate_structured(
            "Complete prompt",
            AdmissionTestResponse,
        )


def test_guarded_transport_disables_proxies(monkeypatch):
    import io
    import urllib.request

    handlers = []

    class MockOpener:
        def open(self, request, **kwargs):
            return io.BytesIO(
                b'{"done": true, '
                b'"response": "{\\"answer\\": \\"ok\\"}"}'
            )

    def build_opener(*args):
        handlers.extend(args)
        return MockOpener()

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        build_opener,
    )

    monkeypatch.setenv(
        "HTTP_PROXY",
        "http://example.com:8080",
    )

    client = OllamaClient(
        admission_guard=lambda prompt: None,
    )

    result = client.generate_structured(
        "Complete prompt",
        AdmissionTestResponse,
    )

    proxies = [
        handler
        for handler in handlers
        if isinstance(
            handler,
            urllib.request.ProxyHandler,
        )
    ]

    assert result.answer == "ok"
    assert len(proxies) == 1
    assert proxies[0].proxies == {}


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_guarded_transport_rejects_redirect_without_retry(
    monkeypatch,
    status,
):
    import urllib.request

    admissions = []
    requests = []

    def build_opener(*handlers):
        redirect = next(
            handler
            for handler in handlers
            if isinstance(
                handler,
                urllib.request.HTTPRedirectHandler,
            )
        )

        class MockOpener:
            def open(self, request, **kwargs):
                requests.append(request)

                return redirect.redirect_request(
                    request,
                    None,
                    status,
                    "Redirect",
                    {},
                    "http://example.com/api/generate",
                )

        return MockOpener()

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        build_opener,
    )

    client = OllamaClient(
        max_retries=2,
        admission_guard=admissions.append,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="redirects are prohibited",
    ):
        client.generate_structured(
            "Complete prompt",
            AdmissionTestResponse,
        )

    assert len(admissions) == 1
    assert len(requests) == 1


def test_guarded_transport_never_uses_default_urlopen(
    monkeypatch,
):
    import urllib.request

    def forbidden(*args, **kwargs):
        pytest.fail("Guarded inference used unrestricted transport.")

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        forbidden,
    )

    client = OllamaClient(
        admission_guard=lambda prompt: None,
    )

    mock_admission_transport(
        monkeypatch,
        client,
        lambda prompt, schema: {
            "response": '{"answer": "success"}',
        },
    )

    result = client.generate_structured(
        "Complete prompt",
        AdmissionTestResponse,
    )

    assert result.answer == "success"

# ============================================================
# Structured admission exception metadata
# ============================================================

from src.llm_client import LLMAdmissionError, LLMClientError


def test_structured_admission_legacy_exception():
    error = LLMAdmissionError("Admission rejected.")

    assert str(error) == "Admission rejected."
    assert error.reason is None
    assert error.resource_failure is None
    assert isinstance(error, LLMClientError)


def test_structured_admission_reason():
    error = LLMAdmissionError(
        "Admission rejected.",
        reason="configuration_changed",
    )

    assert error.reason == "configuration_changed"
    assert error.resource_failure is None


def test_structured_admission_resource_failure():
    error = LLMAdmissionError(
        "Admission rejected.",
        reason="resource_constraint",
        resource_failure="incompatible_resident_model",
    )

    assert error.reason == "resource_constraint"
    assert (
        error.resource_failure
        == "incompatible_resident_model"
    )
    assert str(error) == "Admission rejected."


def test_structured_admission_identity_failure():
    error = LLMAdmissionError(
        "Admission rejected.",
        reason="model_identity_mismatch",
        resource_failure="embedding_identity_mismatch",
    )

    assert error.reason == "model_identity_mismatch"
    assert (
        error.resource_failure
        == "embedding_identity_mismatch"
    )


@pytest.mark.parametrize(
    "reason",
    ["", " ", 123, True, [], {}],
)
def test_structured_admission_invalid_reason(reason):
    with pytest.raises(ValueError):
        LLMAdmissionError(
            "Admission rejected.",
            reason=reason,
        )


@pytest.mark.parametrize(
    "resource_failure",
    ["", " ", 123, True, [], {}],
)
def test_structured_admission_invalid_resource_failure(
    resource_failure,
):
    with pytest.raises(ValueError):
        LLMAdmissionError(
            "Admission rejected.",
            reason="resource_constraint",
            resource_failure=resource_failure,
        )


@pytest.mark.parametrize(
    "reason",
    [
        None,
        "configuration_changed",
        "runtime_discovery_unavailable",
        "model_unavailable",
    ],
)
def test_structured_admission_incompatible_reason(reason):
    with pytest.raises(ValueError):
        LLMAdmissionError(
            "Admission rejected.",
            reason=reason,
            resource_failure="incompatible_resident_model",
        )


@pytest.mark.parametrize(
    "attribute",
    ["reason", "resource_failure"],
)
def test_structured_admission_read_only_property(attribute):
    error = LLMAdmissionError(
        "Admission rejected.",
        reason="resource_constraint",
        resource_failure="incompatible_resident_model",
    )

    with pytest.raises(AttributeError):
        setattr(error, attribute, "changed")


def test_structured_admission_exception_propagation():
    with pytest.raises(LLMClientError) as captured:
        raise LLMAdmissionError(
            "Admission rejected.",
            reason="resource_constraint",
            resource_failure="insufficient_free_memory",
        )

    assert isinstance(captured.value, LLMAdmissionError)
    assert captured.value.reason == "resource_constraint"
    assert (
        captured.value.resource_failure
        == "insufficient_free_memory"
    )