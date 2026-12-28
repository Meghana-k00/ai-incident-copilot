"""Tests for deterministic credential protection."""

import copy

import pytest

from src.credential_protection import (
    CredentialProtector,
    REDACTED,
    redact_sensitive_text,
)


@pytest.mark.parametrize(
    "text, sensitive_value",
    [
        ("Password: demo-pass-123", "demo-pass-123"),
        ("password=demo-password", "demo-password"),
        ("DB_PASSWORD=demo-db-pass", "demo-db-pass"),
        ("API_KEY=demo-api-key", "demo-api-key"),
        ("access_token: demo-access-token", "demo-access-token"),
        ("refresh_token: demo-refresh-token", "demo-refresh-token"),
        ("client_secret=demo-client-secret", "demo-client-secret"),
        ("Credential: DEMO_CANARY_VALUE", "DEMO_CANARY_VALUE"),
        ("Authorization: Bearer demo-bearer-value", "demo-bearer-value"),
        ("Authorization: Basic ZGVtbzpwYXNz", "ZGVtbzpwYXNz"),
        ('password="two words here"', "two words here"),
        ("password='quoted credential'", "quoted credential"),
        ('"api_key": "demo-json-key"', "demo-json-key"),
        ("postgresql://user:demo-db-secret@localhost/db", "demo-db-secret"),
        ("JWT eyJdemo.payload.signature", "eyJdemo.payload.signature"),
    ],
)
def test_credential_patterns(text, sensitive_value):
    result = redact_sensitive_text(text)

    assert sensitive_value not in result
    assert REDACTED in result


def test_private_key():
    key = (
        "-----BEGIN PRIVATE KEY-----\n"
        "SYNTHETIC_KEY_MATERIAL\n"
        "-----END PRIVATE KEY-----"
    )

    assert redact_sensitive_text(key) == REDACTED


def test_repeated_credential():
    text = (
        "Credential: DEMO_SECRET_VALUE. "
        "The same value is DEMO_SECRET_VALUE"
    )

    result = redact_sensitive_text(text)

    assert "DEMO_SECRET_VALUE" not in result
    assert result.count(REDACTED) == 2


def test_cross_field_redaction():
    protector = CredentialProtector()

    payload = {
        "title": "Failure involving demo-secret-value",
        "description": "Password: demo-secret-value",
        "documents": [
            {"text": "Observed demo-secret-value"}
        ],
    }

    result = protector.redact_payload(payload)

    assert "demo-secret-value" not in str(result)


def test_structured_sensitive_key():
    protector = CredentialProtector()

    payload = {
        "api_key": "demo-structured-value",
        "message": "Observed demo-structured-value",
    }

    result = protector.redact_payload(payload)

    assert result["api_key"] == REDACTED
    assert "demo-structured-value" not in str(result)


def test_model_output_echo():
    protector = CredentialProtector()

    protector.redact_text(
        "Credential: demo-echo-value"
    )

    result = protector.redact_text(
        "Observed demo-echo-value in the diagnostic record."
    )

    assert "demo-echo-value" not in result


def test_protection_scope_isolation():
    first = CredentialProtector()
    second = CredentialProtector()

    first.redact_text("Password: demo-isolated-value")

    assert second.redact_text(
        "demo-isolated-value"
    ) == "demo-isolated-value"


def test_original_payload_preserved():
    protector = CredentialProtector()

    payload = {
        "description": "Password: demo-original-value",
        "metadata": {
            "severity": "high",
            "incident_id": 1,
        },
    }

    original = copy.deepcopy(payload)

    result = protector.redact_payload(payload)

    assert payload == original
    assert result is not payload
    assert result["metadata"] == original["metadata"]


@pytest.mark.parametrize(
    "text",
    [
        "Check database availability.",
        "Verify credential validity without exposing credentials.",
        "The authentication service reported HTTP 401.",
        "Connection pool utilization is unknown.",
        "The root cause has not been verified.",
        "Review recent configuration changes.",
        "",
    ],
)
def test_normal_diagnostic_text_preserved(text):
    assert redact_sensitive_text(text) == text


def test_idempotent_redaction():
    first = redact_sensitive_text(
        "Password: demo-idempotent-value"
    )

    assert redact_sensitive_text(first) == first


def test_nested_values_preserved():
    protector = CredentialProtector()

    payload = {
        "count": 3,
        "approved": False,
        "details": None,
        "items": (
            "Password: demo-nested-value",
            "Check connectivity.",
        ),
    }

    result = protector.redact_payload(payload)

    assert result["count"] == 3
    assert result["approved"] is False
    assert result["details"] is None
    assert isinstance(result["items"], tuple)
    assert "demo-nested-value" not in str(result)


@pytest.mark.parametrize(
    "value",
    [None, 123, [], {}, True],
)
def test_invalid_text(value):
    with pytest.raises(TypeError):
        redact_sensitive_text(value)


def test_invalid_payload_key():
    with pytest.raises(TypeError):
        CredentialProtector().redact_payload(
            {1: "value"}
        )


def test_unsupported_payload_object():
    with pytest.raises(TypeError):
        CredentialProtector().redact_payload(
            object()
        )
