
from unittest.mock import MagicMock

import pytest

from src.hybrid_retrieval import HybridRetriever


@pytest.fixture
def mock_retriever():
    retriever = MagicMock()

    retriever.collection.get.return_value = {
        "ids": [
            "database.md",
            "network.md",
            "security.md",
        ],
        "documents": [
            "Database connection timeout failed queries",
            "DNS resolution network connectivity failure",
            "Suspicious login credential compromise",
        ],
        "metadatas": [
            {"source": "database.md"},
            {"source": "network.md"},
            {"source": "security.md"},
        ],
    }

    retriever.search.return_value = [
        {
            "id": "database.md",
            "text": "Database connection timeout failed queries",
            "metadata": {"source": "database.md"},
            "distance": 0.20,
        },
        {
            "id": "network.md",
            "text": "DNS resolution network connectivity failure",
            "metadata": {"source": "network.md"},
            "distance": 0.35,
        },
    ]

    return retriever


def test_hybrid_returns_relevant_document(mock_retriever):
    hybrid = HybridRetriever(mock_retriever)

    results = hybrid.search("database connection timeout")

    assert results[0]["id"] == "database.md"
    assert results[0]["rrf_score"] > 0
    assert results[0]["keyword_score"] > 0


def test_hybrid_preserves_semantic_distance(mock_retriever):
    hybrid = HybridRetriever(mock_retriever)

    results = hybrid.search("database connection")

    assert results[0]["distance"] == 0.20


def test_hybrid_preserves_metadata(mock_retriever):
    hybrid = HybridRetriever(mock_retriever)

    results = hybrid.search("database connection")

    assert results[0]["metadata"] == {
        "source": "database.md"
    }


def test_hybrid_respects_top_k(mock_retriever):
    hybrid = HybridRetriever(mock_retriever)

    results = hybrid.search(
        "database network",
        top_k=1,
    )

    assert len(results) == 1


def test_hybrid_rejects_keyword_only_candidates(mock_retriever):
    hybrid = HybridRetriever(mock_retriever)

    results = hybrid.search(
        "database suspicious login"
    )

    retrieved_ids = {
        document["id"] for document in results
    }

    assert "security.md" not in retrieved_ids


def test_hybrid_returns_semantic_only_candidates(mock_retriever):
    hybrid = HybridRetriever(mock_retriever)

    results = hybrid.search("unmatchedword")

    assert len(results) == 2
    assert results[0]["id"] == "database.md"


def test_hybrid_rejects_no_semantic_matches(mock_retriever):
    mock_retriever.search.return_value = []

    hybrid = HybridRetriever(mock_retriever)

    assert hybrid.search("chocolate cake") == []


def test_hybrid_empty_collection(mock_retriever):
    mock_retriever.collection.get.return_value = {
        "ids": [],
        "documents": [],
        "metadatas": [],
    }

    hybrid = HybridRetriever(mock_retriever)

    assert hybrid.search("database") == []

    mock_retriever.search.assert_not_called()


def test_hybrid_passes_semantic_parameters(mock_retriever):
    hybrid = HybridRetriever(mock_retriever)

    hybrid.search(
        "database",
        top_k=2,
        candidate_k=5,
        max_distance=0.40,
    )

    mock_retriever.search.assert_called_once_with(
        "database",
        top_k=5,
        max_distance=0.40,
    )


def test_hybrid_loads_indexed_documents(mock_retriever):
    hybrid = HybridRetriever(mock_retriever)

    hybrid.search("database")

    mock_retriever.collection.get.assert_called_once_with(
        include=["documents", "metadatas"]
    )


@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123],
)
def test_hybrid_invalid_query(mock_retriever, query):
    hybrid = HybridRetriever(mock_retriever)

    with pytest.raises(ValueError, match="query"):
        hybrid.search(query)


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5, "3"],
)
def test_hybrid_invalid_top_k(mock_retriever, top_k):
    hybrid = HybridRetriever(mock_retriever)

    with pytest.raises(ValueError, match="top_k"):
        hybrid.search("database", top_k=top_k)


@pytest.mark.parametrize(
    "candidate_k",
    [0, -1, True, 1.5, "6", 2],
)
def test_hybrid_invalid_candidate_k(
    mock_retriever,
    candidate_k,
):
    hybrid = HybridRetriever(mock_retriever)

    with pytest.raises(ValueError, match="candidate_k"):
        hybrid.search(
            "database",
            top_k=3,
            candidate_k=candidate_k,
        )
