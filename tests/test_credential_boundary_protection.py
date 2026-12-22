"""REST, MCP and retrieval credential boundary tests."""

from types import SimpleNamespace

import pytest

from fastapi import HTTPException

from src import main
from src import mcp_server
from src.credential_protection import (
    active_credential_protector,
    redact_sensitive_text,
)

from src.retrieval import IncidentRetriever


SECRET = "DEMO_BOUNDARY_CREDENTIAL"


def incident():
    return {
        "id": 1,
        "title": "Authentication failure",
        "description": (
            f"Authentication failed. Credential: {SECRET}"
        ),
        "severity": "medium",
        "service_name": "authentication",
        "status": "open",
    }


def investigation_result():

    return {
        "incident_id": 1,
        "status": "completed",
        "request_classification": None,
        "investigation": f"Observed {SECRET}",
        "retrieved_documents": [
            {
                "id": "runbook.md",
                "text": (
                    "Historical credential "
                    f"{SECRET}"
                ),
                "metadata": {
                    "password": "DEMO_METADATA_SECRET",
                },
                "distance": 0.1,
            }
        ],
    }


@pytest.mark.parametrize(
    "architecture",
    ["single_agent", "multi_agent"],
)
def test_rest_investigation_boundary(
    monkeypatch,
    architecture,
):

    original = incident()

    monkeypatch.setattr(
        main.database,
        "get_incident_by_id",
        lambda incident_id: original,
    )

    def fake_investigator(record, **kwargs):

        protector = active_credential_protector()

        assert protector is not None

        assert protector.redact_known_text(
            SECRET
        ) == "[REDACTED]"

        assert record == original

        return investigation_result()

    name = (
        "investigate_incident_multi_agent"
        if architecture == "multi_agent"
        else "investigate_incident"
    )

    monkeypatch.setattr(
        main,
        name,
        fake_investigator,
    )

    request = SimpleNamespace(
        state=SimpleNamespace(
            request_id="credential-test",
        )
    )

    result = main.investigate_incident_endpoint(
        1,
        request,
        architecture=architecture,
    )

    assert SECRET not in str(result)

    assert "DEMO_METADATA_SECRET" not in str(result)

    assert result["status"] == "completed"

    assert SECRET in original["description"]

    assert active_credential_protector() is None


@pytest.mark.parametrize(
    "exception_type,status_code",
    [
        (ValueError, 422),
        (RuntimeError, 503),
    ],
)
def test_rest_error_detail_protected(
    monkeypatch,
    exception_type,
    status_code,
):

    monkeypatch.setattr(
        main.database,
        "get_incident_by_id",
        lambda incident_id: incident(),
    )

    def failed_investigator(*args, **kwargs):

        raise exception_type(
            f"Unable to investigate {SECRET}"
        )

    monkeypatch.setattr(
        main,
        "investigate_incident",
        failed_investigator,
    )

    request = SimpleNamespace(
        state=SimpleNamespace(
            request_id="credential-error-test",
        )
    )

    with pytest.raises(HTTPException) as captured:

        main.investigate_incident_endpoint(
            1,
            request,
        )

    assert captured.value.status_code == status_code

    assert SECRET not in captured.value.detail

    assert "[REDACTED]" in captured.value.detail


def test_rest_sensitive_metadata_key_rejected(
    monkeypatch,
):

    monkeypatch.setattr(
        main.database,
        "get_incident_by_id",
        lambda incident_id: incident(),
    )

    result = investigation_result()

    result["retrieved_documents"][0]["metadata"] = {
        SECRET: "untrusted metadata",
    }

    monkeypatch.setattr(
        main,
        "investigate_incident",
        lambda *args, **kwargs: result,
    )

    request = SimpleNamespace(
        state=SimpleNamespace(
            request_id="credential-key-test",
        )
    )

    with pytest.raises(HTTPException) as captured:

        main.investigate_incident_endpoint(
            1,
            request,
        )

    assert SECRET not in captured.value.detail


def test_mcp_knowledge_query_and_echo_protected(
    monkeypatch,
):

    queries = []

    def search(**kwargs):

        queries.append(kwargs["query"])

        return [
            {
                "id": "runbook.md",
                "text": f"Observed {SECRET}",
            }
        ]

    monkeypatch.setattr(
        mcp_server,
        "_get_retriever",
        lambda: SimpleNamespace(search=search),
    )

    result = mcp_server.search_incident_knowledge(
        f"Authentication failure. Bearer {SECRET}"
    )

    assert len(queries) == 1

    assert SECRET not in queries[0]
    assert SECRET not in str(result)

    assert "[REDACTED]" in queries[0]
    assert result["count"] == 1


def test_mcp_incident_cross_field_protection():

    original = incident()

    original["title"] = f"Observed {SECRET}"

    result = mcp_server._serialize_incident(
        original
    )

    assert SECRET not in str(result)

    assert result["status"] == "open"
    assert result["id"] == 1

    assert SECRET in original["title"]


def test_mcp_investigation_boundary(
    monkeypatch,
):

    monkeypatch.setattr(
        mcp_server.database,
        "get_incident_by_id",
        lambda incident_id: incident(),
    )

    monkeypatch.setattr(
        mcp_server,
        "_get_retriever",
        lambda: object(),
    )

    def fake_investigator(record, **kwargs):

        protector = active_credential_protector()

        assert protector is not None

        assert protector.redact_known_text(
            SECRET
        ) == "[REDACTED]"

        return investigation_result()

    monkeypatch.setattr(
        mcp_server,
        "_get_investigator",
        lambda architecture: fake_investigator,
    )

    result = mcp_server.investigate_incident(1)

    assert SECRET not in str(result)
    assert result["status"] == "completed"

    assert result["architecture"] == "single_agent"

    assert active_credential_protector() is None


def test_mcp_report_document_cross_field_protection():

    result = investigation_result()

    result["retrieved_documents"][0]["text"] = (
        f"Password: {SECRET}"
    )

    protected = mcp_server._serialize_investigation(
        result=result,
        incident_id=1,
        architecture="single_agent",
        request_id="credential-serialization-test",
    )

    assert SECRET not in str(protected)

    assert protected["retrieved_documents"][0]["id"] == (
        "runbook.md"
    )


def test_direct_embedding_query_protected(
    monkeypatch,
):

    retriever = object.__new__(
        IncidentRetriever
    )

    retriever.collection = SimpleNamespace(
        name="synthetic-collection",
        count=lambda: 1,
        query=lambda **kwargs: {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        },
    )

    queries = []

    def fake_embed(text):
        queries.append(text)
        return [0.1, 0.2]

    monkeypatch.setattr(
        retriever,
        "_embed",
        fake_embed,
    )

    result = retriever.search(
        f"Authentication failure. Credential: {SECRET}"
    )

    assert result == []
    assert len(queries) == 1
    assert SECRET not in queries[0]


def test_normal_bearer_instruction_preserved():

    text = "Bearer token required."

    assert redact_sensitive_text(text) == text
