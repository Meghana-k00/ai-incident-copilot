"""FastAPI integration tests for request resource protection."""

import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src import main
from src.request_limits import MAX_REQUEST_BODY_BYTES


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def database_guard(monkeypatch):
    operation = Mock(
        side_effect=AssertionError(
            "Database operation must not execute"
        )
    )

    monkeypatch.setattr(
        main.database,
        "get_incident_by_id",
        operation,
    )

    return operation


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/incidents"),
        ("PATCH", "/incidents/1/status"),
        ("DELETE", "/incidents/1"),
        ("POST", "/incidents/1/investigate"),
        ("POST", "/approvals/1/decision"),
        ("POST", "/incidents/1/approval-request"),
    ],
)
def test_oversized_request_rejected(
    client,
    database_guard,
    method,
    path,
):
    response = client.request(
        method,
        path,
        content=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
        headers={
            "Content-Type": "application/json",
            "X-Request-ID": "resource-limit-test",
        },
    )

    assert response.status_code == 413

    assert response.json() == {
        "detail": "Request body exceeds the permitted size."
    }

    assert response.headers["X-Request-ID"] == (
        "resource-limit-test"
    )

    database_guard.assert_not_called()


def test_generated_request_id_preserved(client):
    response = client.post(
        "/incidents",
        content=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
    )

    assert response.status_code == 413
    assert response.headers.get("X-Request-ID")


def test_chunked_oversized_request(client):
    def chunks():
        yield b"x" * (MAX_REQUEST_BODY_BYTES // 2)
        yield b"x" * (MAX_REQUEST_BODY_BYTES // 2)
        yield b"x"

    response = client.post(
        "/incidents",
        content=chunks(),
        headers={
            "Content-Type": "application/json",
            "X-Request-ID": "chunked-limit-test",
        },
    )

    assert response.status_code == 413

    assert response.headers["X-Request-ID"] == (
        "chunked-limit-test"
    )


def test_oversized_description_returns_422(client):
    response = client.post(
        "/incidents",
        json={
            "title": "Database incident",
            "description": "x" * 20001,
            "severity": "high",
            "service_name": "database",
        },
    )

    assert response.status_code == 422

    assert any(
        error["loc"] == ["body", "description"]
        and error["type"] == "string_too_long"
        for error in response.json()["detail"]
    )


def test_normal_request_body_replayed(
    client,
    monkeypatch,
):
    lookup = Mock(return_value=None)

    monkeypatch.setattr(
        main.database,
        "get_incident_by_id",
        lookup,
    )

    response = client.patch(
        "/incidents/999999/status",
        json={"status": "resolved"},
        headers={"X-Request-ID": "normal-request"},
    )

    assert response.status_code == 404

    assert response.headers["X-Request-ID"] == (
        "normal-request"
    )


def test_invalid_json_preserves_validation(client):
    response = client.post(
        "/incidents",
        content=b"invalid JSON",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422


def test_oversized_request_content_not_exposed(client):
    marker = b"internal-sensitive-request"

    response = client.post(
        "/incidents",
        content=marker + b"x" * MAX_REQUEST_BODY_BYTES,
    )

    assert response.status_code == 413
    assert marker not in response.content


def test_normal_read_request_preserved(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "paths" in response.json()


def test_recovery_after_oversized_request(client):
    rejected = client.post(
        "/incidents",
        content=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
    )

    assert rejected.status_code == 413

    recovered = client.get("/openapi.json")

    assert recovered.status_code == 200
