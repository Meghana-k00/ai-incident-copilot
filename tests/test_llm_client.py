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