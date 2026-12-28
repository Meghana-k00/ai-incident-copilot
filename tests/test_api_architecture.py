
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src import main
from src.llm_client import LLMResponseError


ENDPOINT = "/incidents/1/investigate"


@pytest.fixture
def api_context(monkeypatch):
    incident = {
        "id": 1,
        "title": "Database timeout",
        "description": "Database connection timeout reported.",
        "severity": "medium",
        "service_name": "database",
        "status": "open",
    }

    response = {
        "incident_id": 1,
        "status": "completed",
        "request_classification": None,
        "investigation": "Validated investigation response.",
        "retrieved_documents": [],
    }

    retriever = Mock()

    get_incident = Mock(return_value=incident)
    single_agent = Mock(return_value=response)
    multi_agent = Mock(return_value=response)

    monkeypatch.setattr(
        main.database,
        "get_incident_by_id",
        get_incident,
    )

    monkeypatch.setattr(
        main,
        "investigate_incident",
        single_agent,
    )

    monkeypatch.setattr(
        main,
        "investigate_incident_multi_agent",
        multi_agent,
    )

    monkeypatch.setattr(
        main.app.state,
        "retriever",
        retriever,
        raising=False,
    )

    return {
        "client": TestClient(main.app),
        "incident": incident,
        "response": response,
        "retriever": retriever,
        "get_incident": get_incident,
        "single_agent": single_agent,
        "multi_agent": multi_agent,
    }


def test_default_architecture_is_single_agent(api_context):
    response = api_context["client"].post(ENDPOINT)

    assert response.status_code == 200
    assert response.json() == api_context["response"]

    api_context["single_agent"].assert_called_once()
    api_context["multi_agent"].assert_not_called()


def test_explicit_single_agent_selection(api_context):
    response = api_context["client"].post(
        ENDPOINT,
        params={"architecture": "single_agent"},
    )

    assert response.status_code == 200
    api_context["single_agent"].assert_called_once()
    api_context["multi_agent"].assert_not_called()


def test_explicit_multi_agent_selection(api_context):
    response = api_context["client"].post(
        ENDPOINT,
        params={"architecture": "multi_agent"},
    )

    assert response.status_code == 200
    assert response.json() == api_context["response"]

    api_context["multi_agent"].assert_called_once()
    api_context["single_agent"].assert_not_called()


@pytest.mark.parametrize(
    "architecture",
    ["invalid", "auto", "MULTI_AGENT", ""],
)
def test_invalid_architecture_rejected(
    api_context,
    architecture,
):
    response = api_context["client"].post(
        ENDPOINT,
        params={"architecture": architecture},
    )

    assert response.status_code == 422

    api_context["get_incident"].assert_not_called()
    api_context["single_agent"].assert_not_called()
    api_context["multi_agent"].assert_not_called()


@pytest.mark.parametrize(
    "architecture",
    ["single_agent", "multi_agent"],
)
def test_missing_incident_returns_404(
    api_context,
    architecture,
):
    api_context["get_incident"].return_value = None

    response = api_context["client"].post(
        ENDPOINT,
        params={"architecture": architecture},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Incident not found"

    api_context["single_agent"].assert_not_called()
    api_context["multi_agent"].assert_not_called()


@pytest.mark.parametrize(
    "architecture",
    ["single_agent", "multi_agent"],
)
def test_shared_retriever_and_request_id_forwarded(
    api_context,
    architecture,
):
    request_id = "architecture-test-request"

    response = api_context["client"].post(
        ENDPOINT,
        params={"architecture": architecture},
        headers={"X-Request-ID": request_id},
    )

    assert response.status_code == 200

    api_context[architecture].assert_called_once_with(
        api_context["incident"],
        retriever=api_context["retriever"],
        request_id=request_id,
    )


@pytest.mark.parametrize(
    "architecture",
    ["single_agent", "multi_agent"],
)
def test_value_error_returns_422(
    api_context,
    architecture,
):
    api_context[architecture].side_effect = ValueError(
        "Invalid incident information"
    )

    response = api_context["client"].post(
        ENDPOINT,
        params={"architecture": architecture},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Invalid incident information"
    )


@pytest.mark.parametrize(
    "architecture",
    ["single_agent", "multi_agent"],
)
def test_runtime_error_returns_503(
    api_context,
    architecture,
):
    api_context[architecture].side_effect = RuntimeError(
        "Investigation service unavailable"
    )

    response = api_context["client"].post(
        ENDPOINT,
        params={"architecture": architecture},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Investigation service unavailable"
    )


def test_multi_agent_failure_does_not_fallback(api_context):
    api_context["multi_agent"].side_effect = LLMResponseError(
        "Multi-agent investigation could not produce "
        "a validated response."
    )

    response = api_context["client"].post(
        ENDPOINT,
        params={"architecture": "multi_agent"},
    )

    assert response.status_code == 503

    api_context["multi_agent"].assert_called_once()
    api_context["single_agent"].assert_not_called()


def test_single_agent_failure_does_not_switch_architecture(
    api_context,
):
    api_context["single_agent"].side_effect = RuntimeError(
        "Single-agent investigation failed"
    )

    response = api_context["client"].post(ENDPOINT)

    assert response.status_code == 503

    api_context["single_agent"].assert_called_once()
    api_context["multi_agent"].assert_not_called()


def test_architecture_openapi_contract(api_context):
    schema = api_context["client"].get("/openapi.json")

    assert schema.status_code == 200

    endpoint = schema.json()["paths"][
        "/incidents/{incident_id}/investigate"
    ]["post"]

    parameter = next(
        item
        for item in endpoint["parameters"]
        if item["name"] == "architecture"
    )

    assert parameter["in"] == "query"
    assert parameter["required"] is False
    assert parameter["schema"]["default"] == "single_agent"

    assert set(parameter["schema"]["enum"]) == {
        "single_agent",
        "multi_agent",
    }
