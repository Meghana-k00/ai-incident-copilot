"""Credential protection integration tests without live inference."""

import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src import investigation


def make_state(description):
    incident = {
        "id": 1,
        "title": "Authentication failure",
        "description": description,
        "severity": "medium",
        "service_name": "authentication",
        "status": "open",
    }

    return {
        "incident": incident,
        "context": investigation.prepare_investigation(
            incident
        ),
        "model": "qwen2.5:3b",
        "retrieved_documents": [],
    }


def make_answer(observation):
    sections = investigation.REQUIRED_INVESTIGATION_SECTIONS

    return "\n\n".join(
        f"{heading}\n- "
        f"{observation if index == 0 else 'Further verification required.'}"
        for index, heading in enumerate(sections)
    )


def mock_generation(monkeypatch, answer):
    captured = []

    def fake_urlopen(request, timeout=None):
        captured.append(
            json.loads(request.data.decode("utf-8"))
        )
        return nullcontext(object())

    monkeypatch.setattr(
        investigation.urllib.request,
        "urlopen",
        fake_urlopen,
    )

    monkeypatch.setattr(
        investigation,
        "read_bounded_response",
        lambda response: json.dumps({
            "response": answer,
            "done_reason": "stop",
        }).encode("utf-8"),
    )

    monkeypatch.setattr(
        investigation,
        "inference_controller",
        SimpleNamespace(
            acquire=lambda: nullcontext()
        ),
    )

    return captured


def test_retrieval_query_protected():
    state = make_state(
        "Authentication failure. "
        "Credential: DEMO_QUERY_SECRET"
    )

    queries = []

    class RecordingRetriever:
        def search(
            self,
            query,
            top_k=3,
            max_distance=None,
        ):
            queries.append(query)
            return []

    state["retriever"] = RecordingRetriever()

    investigation.retrieve_knowledge_node(state)

    assert len(queries) == 1
    assert "DEMO_QUERY_SECRET" not in queries[0]
    assert "[REDACTED]" in queries[0]
    assert "Authentication failure" in queries[0]


def test_incident_knowledge_memory_and_response(
    monkeypatch,
):
    incident_secret = "DEMO_INCIDENT_SECRET"
    document_secret = "DEMO_DOCUMENT_SECRET"
    memory_secret = "DEMO_MEMORY_SECRET"

    state = make_state(
        "Authentication requests are failing. "
        f"Credential: {incident_secret}"
    )

    state["retrieved_documents"] = [
        {
            "id": "runbook.md",
            "text": (
                f"Password: {document_secret}. "
                f"Historical reference: {memory_secret}"
            ),
        }
    ]

    state["working_memory"] = object()

    memory_json = json.dumps({
        "memories": [
            {
                "historical_resolution": (
                    f"Client secret: {memory_secret}"
                ),
            }
        ]
    })

    monkeypatch.setattr(
        investigation,
        "format_historical_memory_context",
        lambda memory: memory_json,
    )

    original_context = copy.deepcopy(state["context"])

    original_documents = copy.deepcopy(
        state["retrieved_documents"]
    )

    answer = make_answer(
        "Observed values: "
        f"{incident_secret}, "
        f"{document_secret}, "
        f"{memory_secret}."
    )

    captured = mock_generation(
        monkeypatch,
        answer,
    )

    result = investigation.generate_investigation_node(
        state
    )

    assert len(captured) == 1

    prompt = captured[0]["prompt"]

    for secret in (
        incident_secret,
        document_secret,
        memory_secret,
    ):
        assert secret not in prompt
        assert secret not in str(result)

    assert "[REDACTED]" in prompt
    assert "EPISODIC HISTORICAL MEMORY" in prompt
    assert "[REDACTED]" in result["investigation"]

    assert state["context"] == original_context

    assert (
        state["retrieved_documents"]
        == original_documents
    )

    assert result["retrieved_documents"][0]["id"] == (
        "runbook.md"
    )


def test_new_response_credential_detected(monkeypatch):
    state = make_state(
        "Authentication requests are failing."
    )

    answer = make_answer(
        "API key: DEMO_GENERATED_SECRET"
    )

    mock_generation(monkeypatch, answer)

    result = investigation.generate_investigation_node(
        state
    )

    assert "DEMO_GENERATED_SECRET" not in (
        result["investigation"]
    )

    assert "[REDACTED]" in result["investigation"]


def test_deterministic_response_protection():
    state = make_state(
        "Something is wrong. "
        "Password: DEMO_DETERMINISTIC_SECRET"
    )

    state["context"]["request_classification"] = (
        "insufficient_information"
    )

    result = investigation.handle_special_request_node(
        state
    )

    assert "DEMO_DETERMINISTIC_SECRET" not in (
        result["investigation"]
    )

    assert "[REDACTED]" in result["investigation"]


def test_final_result_protection():
    state = make_state(
        "Authentication request failed."
    )

    state["retrieved_documents"] = [
        {
            "id": "runbook.md",
            "text": "Password: DEMO_FINAL_SECRET",
        }
    ]

    state["investigation"] = (
        "Historical value DEMO_FINAL_SECRET"
    )

    result = investigation.finalize_investigation_node(
        state
    )["result"]

    assert "DEMO_FINAL_SECRET" not in str(result)
    assert "[REDACTED]" in result["investigation"]
    assert result["incident_id"] == 1
    assert result["status"] == "completed"
    assert result["retrieved_documents"][0]["id"] == (
        "runbook.md"
    )


def test_normal_generation_preserves_response(
    monkeypatch,
):
    state = make_state(
        "Authentication requests returned HTTP 401."
    )

    answer = make_answer(
        "Authentication requests returned HTTP 401."
    )

    captured = mock_generation(
        monkeypatch,
        answer,
    )

    result = investigation.generate_investigation_node(
        state
    )

    assert result == {
        "investigation": answer,
    }

    assert "HTTP 401" in captured[0]["prompt"]


def test_synthetic_metadata_does_not_enable_memory(
    monkeypatch,
):
    state = make_state(
        "Authentication requests returned HTTP 401."
    )

    state["context"]["metadata_is_synthetic"] = True
    state["working_memory"] = object()

    def forbidden_memory_access(memory):
        pytest.fail(
            "Synthetic metadata must not enable historical memory."
        )

    monkeypatch.setattr(
        investigation,
        "format_historical_memory_context",
        forbidden_memory_access,
    )

    mock_generation(
        monkeypatch,
        make_answer("Authentication failures observed."),
    )

    result = investigation.generate_investigation_node(
        state
    )

    assert result["investigation"]
