"""Resource consumption protection tests."""

from io import BytesIO
from unittest.mock import Mock

import pytest

from src.resource_limits import (
    MAX_OLLAMA_RESPONSE_BYTES,
    ResourceLimitError,
    ResponseSizeLimitError,
    read_bounded_response,
)


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"hello",
        b"123456789",
        b"1234567890",
    ],
)
def test_response_within_limit(body):
    assert read_bounded_response(
        BytesIO(body),
        max_bytes=10,
    ) == body


@pytest.mark.parametrize("size", [11, 100, 10000])
def test_oversized_response_rejected(size):
    response = BytesIO(b"x" * size)

    with pytest.raises(ResponseSizeLimitError):
        read_bounded_response(
            response,
            max_bytes=10,
        )

    assert response.tell() == 11


@pytest.mark.parametrize(
    "invalid",
    [0, -1, True, False, 1.5, None, "100"],
)
def test_invalid_response_limit(invalid):
    response = Mock()

    with pytest.raises(ValueError):
        read_bounded_response(
            response,
            max_bytes=invalid,
        )

    response.read.assert_not_called()


def test_default_response_limit():
    assert MAX_OLLAMA_RESPONSE_BYTES == 2_000_000

    response = Mock()
    response.read.return_value = b"valid"

    assert read_bounded_response(response) == b"valid"

    response.read.assert_called_once_with(2_000_001)


def test_default_exact_boundary():
    body = b"x" * MAX_OLLAMA_RESPONSE_BYTES

    assert read_bounded_response(
        BytesIO(body)
    ) == body


def test_default_boundary_exceeded():
    body = b"x" * (MAX_OLLAMA_RESPONSE_BYTES + 1)

    with pytest.raises(ResponseSizeLimitError):
        read_bounded_response(BytesIO(body))


@pytest.mark.parametrize(
    "invalid_body",
    ["text", None, 123, bytearray(b"test")],
)
def test_invalid_response_body_type(invalid_body):
    response = Mock()
    response.read.return_value = invalid_body

    with pytest.raises(TypeError):
        read_bounded_response(response)


def test_resource_exception_hierarchy():
    assert issubclass(
        ResponseSizeLimitError,
        ResourceLimitError,
    )

    assert issubclass(
        ResourceLimitError,
        RuntimeError,
    )


def test_oversized_response_error_sanitized():
    sensitive_marker = b"internal-sensitive-response"

    with pytest.raises(ResponseSizeLimitError) as captured:
        read_bounded_response(
            BytesIO(sensitive_marker),
            max_bytes=10,
        )

    assert str(captured.value) == (
        "HTTP response exceeds the permitted size."
    )

    assert sensitive_marker.decode() not in str(
        captured.value
    )


def test_transport_read_failure_propagated():
    response = Mock()

    response.read.side_effect = TimeoutError(
        "Simulated transport timeout"
    )

    with pytest.raises(
        TimeoutError,
        match="Simulated transport timeout",
    ):
        read_bounded_response(response)


def test_explicit_bounded_read():
    response = Mock()
    response.read.return_value = b"hello"

    assert read_bounded_response(
        response,
        max_bytes=100,
    ) == b"hello"

    response.read.assert_called_once_with(101)
