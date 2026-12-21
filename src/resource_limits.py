"""Shared resource consumption limits for AI transports."""

from typing import BinaryIO


MAX_OLLAMA_RESPONSE_BYTES = 2_000_000


class ResourceLimitError(RuntimeError):
    """A configured resource consumption limit was exceeded."""


class ResponseSizeLimitError(ResourceLimitError):
    """An HTTP response exceeded the permitted body size."""


def read_bounded_response(
    response: BinaryIO,
    max_bytes: int = MAX_OLLAMA_RESPONSE_BYTES,
) -> bytes:
    """Read a response body without unbounded memory consumption."""

    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError(
            "Response size limit must be a positive integer."
        )

    body = response.read(max_bytes + 1)

    if not isinstance(body, bytes):
        raise TypeError(
            "HTTP response body must contain bytes."
        )

    if len(body) > max_bytes:
        raise ResponseSizeLimitError(
            "HTTP response exceeds the permitted size."
        )

    return body
