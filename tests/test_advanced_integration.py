
from unittest.mock import MagicMock, patch

import pytest

from src.investigation import retrieve_knowledge_node
from src.advanced_retrieval import AdvancedRetriever


@pytest.fixture
def state():
    return {
        "context": {
            "incident_id": "INC-001",
            "title": "Database connection timeout",
            "description": "Application cannot connect to database",
        },
        "request_id": "test-request",
        "retriever": None,
    }


@pytest.fixture
def evidence():
    return {
        "id": "database_incidents.md",
        "text": "Database connection timeout",
        "metadata": {
            "source": "database_incidents.md"
        },
        "distance": 0.20,
        "rerank_score": 0.85,
        "relevance_ratio": 1.0,
    }


def test_default_node_uses_advanced_retrieval(state, evidence):
    with patch(
        "src.investigation.IncidentRetriever"
    ) as base_retriever:
        with patch.object(
            AdvancedRetriever,
            "search",
            return_value=[evidence],
        ) as search:

            result = retrieve_knowledge_node(state)

            base_retriever.assert_called_once()

            search.assert_called_once_with(
                "Incident: Database connection timeout\n"
                "Description: Application cannot connect to database",
                top_k=3,
                candidate_k=6,
                max_distance=0.43,
                min_score_ratio=0.80,
            )

            assert result["retrieved_documents"] == [evidence]


def test_injected_advanced_retriever(state, evidence):
    advanced = AdvancedRetriever(MagicMock())
    state["retriever"] = advanced

    with patch.object(
        advanced,
        "search",
        return_value=[evidence],
    ) as search:

        result = retrieve_knowledge_node(state)

        search.assert_called_once()
        assert result["retrieved_documents"] == [evidence]


def test_legacy_retriever_compatibility(state, evidence):
    legacy = MagicMock()
    legacy.search.return_value = [evidence]

    state["retriever"] = legacy

    result = retrieve_knowledge_node(state)

    legacy.search.assert_called_once_with(
        "Incident: Database connection timeout\n"
        "Description: Application cannot connect to database",
        top_k=3,
        max_distance=0.25,
    )

    assert result["retrieved_documents"] == [evidence]


def test_advanced_retrieval_empty_results(state):
    with patch("src.investigation.IncidentRetriever"):
        with patch.object(
            AdvancedRetriever,
            "search",
            return_value=[],
        ):
            result = retrieve_knowledge_node(state)

            assert result["retrieved_documents"] == []


def test_advanced_retrieval_preserves_scores(state, evidence):
    with patch("src.investigation.IncidentRetriever"):
        with patch.object(
            AdvancedRetriever,
            "search",
            return_value=[evidence],
        ):
            result = retrieve_knowledge_node(state)

            document = result["retrieved_documents"][0]

            assert document["distance"] == 0.20
            assert document["rerank_score"] == 0.85
            assert document["relevance_ratio"] == 1.0


def test_advanced_retrieval_error_propagation(state):
    with patch("src.investigation.IncidentRetriever"):
        with patch.object(
            AdvancedRetriever,
            "search",
            side_effect=RuntimeError("Retrieval unavailable"),
        ):
            with pytest.raises(
                RuntimeError,
                match="Retrieval unavailable",
            ):
                retrieve_knowledge_node(state)
