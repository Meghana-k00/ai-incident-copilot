"""REST request resource protection tests."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from src.models import IncidentCreate
from src.request_limits import (
    MAX_REQUEST_BODY_BYTES,
    RequestBodyLimitMiddleware,
)


def execute_request(chunks, headers=None, limit=10):
    messages = [
        {
            "type": "http.request",
            "body": chunk,
            "more_body": index < len(chunks) - 1,
        }
        for index, chunk in enumerate(chunks)
    ]

    receive = AsyncMock(side_effect=messages)
    sent = []
    received = []

    async def send(message):
        sent.append(message)

    async def endpoint(scope, receive, send):
        message = await receive()
        received.append(message)

        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [],
        })

        await send({
            "type": "http.response.body",
            "body": b"ok",
        })

    middleware = RequestBodyLimitMiddleware(
        endpoint,
        max_bytes=limit,
    )

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/test",
        "headers": headers or [],
    }

    asyncio.run(middleware(scope, receive, send))

    return sent, received, receive


def response_status(sent):
    return next(
        message["status"]
        for message in sent
        if message["type"] == "http.response.start"
    )


@pytest.mark.parametrize(
    "body",
    [b"", b"hello", b"1234567890"],
)
def test_body_within_limit(body):
    sent, received, _ = execute_request([body])

    assert response_status(sent) == 200
    assert len(received) == 1
    assert received[0]["body"] == body
    assert received[0]["more_body"] is False


def test_default_request_limit():
    assert MAX_REQUEST_BODY_BYTES == 262144


def test_declared_oversized_body_rejected_early():
    sent, received, receive = execute_request(
        [b"unused"],
        headers=[(b"content-length", b"11")],
    )

    assert response_status(sent) == 413
    assert received == []
    receive.assert_not_awaited()


def test_actual_oversized_body_without_header():
    sent, received, _ = execute_request(
        [b"x" * 11]
    )

    assert response_status(sent) == 413
    assert received == []


def test_underreported_content_length():
    sent, received, _ = execute_request(
        [b"x" * 11],
        headers=[(b"content-length", b"5")],
    )

    assert response_status(sent) == 413
    assert received == []


def test_chunked_body_within_limit():
    sent, received, receive = execute_request(
        [b"123", b"456", b"7890"]
    )

    assert response_status(sent) == 200
    assert receive.await_count == 3
    assert len(received) == 1
    assert received[0]["body"] == b"1234567890"


def test_chunked_body_exceeds_limit():
    sent, received, receive = execute_request(
        [b"12345", b"678901", b"unused"]
    )

    assert response_status(sent) == 413
    assert received == []
    assert receive.await_count == 2


def test_exact_declared_boundary():
    sent, received, _ = execute_request(
        [b"x" * 10],
        headers=[(b"content-length", b"10")],
    )

    assert response_status(sent) == 200
    assert received[0]["body"] == b"x" * 10


@pytest.mark.parametrize(
    "value",
    [b"", b"-1", b"abc", b"1.5", b"+5"],
)
def test_invalid_content_length(value):
    sent, received, receive = execute_request(
        [b"unused"],
        headers=[(b"content-length", value)],
    )

    assert response_status(sent) == 400
    assert received == []
    receive.assert_not_awaited()


def test_duplicate_content_length():
    sent, received, receive = execute_request(
        [b"unused"],
        headers=[
            (b"content-length", b"5"),
            (b"content-length", b"5"),
        ],
    )

    assert response_status(sent) == 400
    assert received == []
    receive.assert_not_awaited()


def test_extremely_large_content_length():
    sent, received, receive = execute_request(
        [b"unused"],
        headers=[
            (b"content-length", b"9" * 5000)
        ],
    )

    assert response_status(sent) == 413
    assert received == []
    receive.assert_not_awaited()


@pytest.mark.parametrize(
    "invalid",
    [0, -1, True, False, None, 1.5, "100"],
)
def test_invalid_middleware_configuration(invalid):
    with pytest.raises(ValueError):
        RequestBodyLimitMiddleware(
            AsyncMock(),
            max_bytes=invalid,
        )


def test_oversized_request_error_sanitized():
    marker = b"internal-sensitive-request"

    sent, received, _ = execute_request([marker])

    body = next(
        message["body"]
        for message in sent
        if message["type"] == "http.response.body"
    )

    assert response_status(sent) == 413

    assert json.loads(body) == {
        "detail": "Request body exceeds the permitted size."
    }

    assert marker not in body
    assert received == []


def test_non_http_scope_bypassed():
    endpoint = AsyncMock()
    receive = AsyncMock()
    send = AsyncMock()

    scope = {"type": "lifespan"}

    middleware = RequestBodyLimitMiddleware(endpoint)

    asyncio.run(middleware(scope, receive, send))

    endpoint.assert_awaited_once_with(
        scope, receive, send
    )

    receive.assert_not_awaited()


def test_disconnected_request_not_processed():
    endpoint = AsyncMock()
    send = AsyncMock()

    receive = AsyncMock(
        return_value={"type": "http.disconnect"}
    )

    middleware = RequestBodyLimitMiddleware(endpoint)

    asyncio.run(
        middleware(
            {"type": "http", "headers": []},
            receive,
            send,
        )
    )

    endpoint.assert_not_awaited()
    send.assert_not_awaited()


@pytest.mark.parametrize("length", [10, 20000])
def test_incident_description_within_limit(length):
    incident = IncidentCreate(
        title="Database incident",
        description="x" * length,
        severity="high",
        service_name="database",
    )

    assert len(incident.description) == length


def test_incident_description_exceeds_limit():
    with pytest.raises(ValidationError) as captured:
        IncidentCreate(
            title="Database incident",
            description="x" * 20001,
            severity="high",
            service_name="database",
        )

    assert any(
        error["loc"] == ("description",)
        and error["type"] == "string_too_long"
        for error in captured.value.errors()
    )
