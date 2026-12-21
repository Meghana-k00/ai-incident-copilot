"""Transport-level resource exhaustion protection tests."""

import json
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from src import llm_client
from src.concurrency import InferenceConcurrencyController
from src.llm_client import OllamaClient
from src.resource_limits import (
    MAX_OLLAMA_RESPONSE_BYTES,
    ResponseSizeLimitError,
)


class SampleOutput(BaseModel):
    answer: str


@pytest.fixture
def controller(monkeypatch):
    instance = InferenceConcurrencyController(
        max_concurrent=1,
        max_queue_size=0,
    )

    monkeypatch.setattr(
        llm_client,
        "inference_controller",
        instance,
    )

    return instance


def make_response(body):
    stream = BytesIO(body)

    response = MagicMock()
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    response.read.side_effect = stream.read

    return response, stream


def oversized_body():
    return b"x" * (MAX_OLLAMA_RESPONSE_BYTES + 100)


def valid_body():
    return json.dumps({
        "response": json.dumps({
            "answer": "valid response"
        }),
        "done": True,
        "done_reason": "stop",
    }).encode("utf-8")


def test_structured_oversized_response_rejected(controller):
    client = OllamaClient(max_retries=0)
    response, stream = make_response(oversized_body())

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=response,
    ):
        with pytest.raises(ResponseSizeLimitError):
            client.generate_structured(
                "Analyze incident.",
                SampleOutput,
            )

    response.read.assert_called_once_with(
        MAX_OLLAMA_RESPONSE_BYTES + 1
    )

    assert stream.tell() == MAX_OLLAMA_RESPONSE_BYTES + 1


def test_oversized_response_releases_permit(controller):
    client = OllamaClient(max_retries=0)
    response, _ = make_response(oversized_body())

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=response,
    ):
        with pytest.raises(ResponseSizeLimitError):
            client.generate_structured(
                "Analyze incident.",
                SampleOutput,
            )

    snapshot = controller.snapshot()

    assert snapshot["active"] == 0
    assert snapshot["available"] == 1
    assert snapshot["accepted"] == 1
    assert snapshot["failed"] == 1
    assert snapshot["completed"] == 0


@pytest.mark.parametrize("max_retries", [0, 1, 2])
def test_oversized_response_not_retried(
    controller,
    max_retries,
):
    client = OllamaClient(max_retries=max_retries)
    response, _ = make_response(oversized_body())

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=response,
    ) as transport:
        with pytest.raises(ResponseSizeLimitError):
            client.generate_structured(
                "Analyze incident.",
                SampleOutput,
            )

    assert transport.call_count == 1
    assert controller.snapshot()["active"] == 0


def test_oversized_response_error_sanitized(controller):
    marker = b"internal-sensitive-response"

    body = marker + (
        b"x" * MAX_OLLAMA_RESPONSE_BYTES
    )

    client = OllamaClient(max_retries=0)
    response, _ = make_response(body)

    with patch(
        "src.llm_client.urllib.request.urlopen",
        return_value=response,
    ):
        with pytest.raises(
            ResponseSizeLimitError
        ) as captured:
            client.generate_structured(
                "Analyze incident.",
                SampleOutput,
            )

    assert str(captured.value) == (
        "HTTP response exceeds the permitted size."
    )

    assert marker.decode() not in str(captured.value)


def test_recovery_after_oversized_response(controller):
    client = OllamaClient(max_retries=0)

    oversized, _ = make_response(oversized_body())
    valid, _ = make_response(valid_body())

    with patch(
        "src.llm_client.urllib.request.urlopen",
        side_effect=[oversized, valid],
    ) as transport:

        with pytest.raises(ResponseSizeLimitError):
            client.generate_structured(
                "Analyze incident.",
                SampleOutput,
            )

        client.generate_structured(
            "Analyze incident.",
            SampleOutput,
        )

    assert transport.call_count == 2

    snapshot = controller.snapshot()

    assert snapshot["active"] == 0
    assert snapshot["available"] == 1
    assert snapshot["accepted"] == 2
    assert snapshot["failed"] == 1
    assert snapshot["completed"] == 1


@pytest.fixture
def narrative_transport(monkeypatch):
    from src import investigation

    instance = InferenceConcurrencyController(
        max_concurrent=1,
        max_queue_size=0,
    )

    monkeypatch.setattr(
        investigation,
        "inference_controller",
        instance,
    )

    return investigation, instance


@pytest.fixture
def embedding_transport(monkeypatch):
    from src import retrieval
    from types import SimpleNamespace
    import inspect

    instance = InferenceConcurrencyController(
        max_concurrent=1,
        max_queue_size=0,
    )

    monkeypatch.setattr(
        retrieval,
        "inference_controller",
        instance,
    )

    classes = [
        obj
        for obj in vars(retrieval).values()
        if inspect.isclass(obj)
        and obj.__module__ == retrieval.__name__
        and "_embed" in vars(obj)
    ]

    assert len(classes) == 1

    embed = classes[0]._embed

    owner = SimpleNamespace(
        embedding_model="nomic-embed-text"
    )

    return embed, owner, instance


def test_narrative_oversized_response(narrative_transport):
    from tests.test_investigation import (
        sample_incident,
        FakeRetriever,
    )

    investigation, controller = narrative_transport

    response, stream = make_response(oversized_body())

    with patch(
        "src.investigation.urllib.request.urlopen",
        return_value=response,
    ) as transport:
        with pytest.raises(ResponseSizeLimitError):
            investigation.investigate_incident(
                sample_incident(),
                retriever=FakeRetriever(),
            )

    assert transport.call_count == 1

    response.read.assert_called_once_with(
        MAX_OLLAMA_RESPONSE_BYTES + 1
    )

    assert stream.tell() == MAX_OLLAMA_RESPONSE_BYTES + 1

    snapshot = controller.snapshot()

    assert snapshot["active"] == 0
    assert snapshot["available"] == 1
    assert snapshot["accepted"] == 1
    assert snapshot["failed"] == 1


def test_narrative_resource_recovery(narrative_transport):
    from tests.test_investigation import (
        sample_incident,
        FakeRetriever,
        VALID_INVESTIGATION_RESPONSE,
    )

    investigation, controller = narrative_transport

    oversized, _ = make_response(oversized_body())

    valid, _ = make_response(
        json.dumps({
            "response": VALID_INVESTIGATION_RESPONSE
        }).encode("utf-8")
    )

    with patch(
        "src.investigation.urllib.request.urlopen",
        side_effect=[oversized, valid],
    ) as transport:

        with pytest.raises(ResponseSizeLimitError):
            investigation.investigate_incident(
                sample_incident(),
                retriever=FakeRetriever(),
            )

        result = investigation.investigate_incident(
            sample_incident(),
            retriever=FakeRetriever(),
        )

    assert result["incident_id"] == 1
    assert result["investigation"]
    assert transport.call_count == 2

    snapshot = controller.snapshot()

    assert snapshot["active"] == 0
    assert snapshot["available"] == 1
    assert snapshot["failed"] == 1
    assert snapshot["completed"] == 1


def test_embedding_oversized_response(embedding_transport):
    embed, owner, controller = embedding_transport

    response, stream = make_response(oversized_body())

    with patch(
        "src.retrieval.urllib.request.urlopen",
        return_value=response,
    ) as transport:
        with pytest.raises(ResponseSizeLimitError):
            embed(owner, "database timeout")

    assert transport.call_count == 1

    response.read.assert_called_once_with(
        MAX_OLLAMA_RESPONSE_BYTES + 1
    )

    assert stream.tell() == MAX_OLLAMA_RESPONSE_BYTES + 1

    snapshot = controller.snapshot()

    assert snapshot["active"] == 0
    assert snapshot["available"] == 1
    assert snapshot["accepted"] == 1
    assert snapshot["failed"] == 1


def test_embedding_resource_recovery(embedding_transport):
    embed, owner, controller = embedding_transport

    oversized, _ = make_response(oversized_body())

    valid, _ = make_response(
        json.dumps({
            "embedding": [1.0, 0.0, 0.0]
        }).encode("utf-8")
    )

    with patch(
        "src.retrieval.urllib.request.urlopen",
        side_effect=[oversized, valid],
    ) as transport:

        with pytest.raises(ResponseSizeLimitError):
            embed(owner, "database timeout")

        result = embed(owner, "database timeout")

    assert result == [1.0, 0.0, 0.0]
    assert transport.call_count == 2

    snapshot = controller.snapshot()

    assert snapshot["active"] == 0
    assert snapshot["available"] == 1
    assert snapshot["failed"] == 1
    assert snapshot["completed"] == 1


@pytest.mark.parametrize(
    "transport_name",
    ["narrative", "embedding"],
)
def test_resource_transport_error_sanitized(
    transport_name,
    narrative_transport,
    embedding_transport,
):
    from tests.test_investigation import (
        sample_incident,
        FakeRetriever,
    )

    marker = b"internal-sensitive-response"

    response, _ = make_response(
        marker + b"x" * MAX_OLLAMA_RESPONSE_BYTES
    )

    if transport_name == "narrative":
        investigation, _ = narrative_transport

        with patch(
            "src.investigation.urllib.request.urlopen",
            return_value=response,
        ):
            with pytest.raises(
                ResponseSizeLimitError
            ) as captured:
                investigation.investigate_incident(
                    sample_incident(),
                    retriever=FakeRetriever(),
                )

    else:
        embed, owner, _ = embedding_transport

        with patch(
            "src.retrieval.urllib.request.urlopen",
            return_value=response,
        ):
            with pytest.raises(
                ResponseSizeLimitError
            ) as captured:
                embed(owner, "database timeout")

    assert str(captured.value) == (
        "HTTP response exceeds the permitted size."
    )

    assert marker.decode() not in str(captured.value)


@pytest.mark.parametrize(
    "error_type",
    [
        ResponseSizeLimitError,
        pytest.param(
            RuntimeError,
            id="generic-runtime-error",
        ),
    ],
)
def test_resource_failure_blocks_fallback(error_type):
    from src.model_router import (
        classify_recovery_failure,
        RecoveryStatus,
        RecoveryReason,
    )

    error = error_type(
        "HTTP response exceeds the permitted size."
    )

    decision = classify_recovery_failure(error)

    assert decision.status == RecoveryStatus.BLOCKED

    assert decision.reason == (
        RecoveryReason.NON_RECOVERABLE_FAILURE
    )


def test_base_resource_failure_blocks_fallback():
    from src.resource_limits import ResourceLimitError
    from src.model_router import (
        classify_recovery_failure,
        RecoveryStatus,
        RecoveryReason,
    )

    decision = classify_recovery_failure(
        ResourceLimitError(
            "Resource consumption limit exceeded."
        )
    )

    assert decision.status == RecoveryStatus.BLOCKED

    assert decision.reason == (
        RecoveryReason.NON_RECOVERABLE_FAILURE
    )
