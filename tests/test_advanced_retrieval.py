
from unittest.mock import MagicMock

import pytest

from src.advanced_retrieval import AdvancedRetriever


@pytest.fixture
def retriever():
    advanced = AdvancedRetriever(MagicMock())

    advanced.hybrid_retriever = MagicMock()

    advanced.hybrid_retriever.search.return_value = [
        {
            "id": "database.md",
            "distance": 0.20,
            "keyword_score": 4.0,
            "rrf_score": 0.032,
            "text": "Database connection timeout",
            "metadata": {"source": "database.md"},
        },
        {
            "id": "network.md",
            "distance": 0.42,
            "keyword_score": 0.1,
            "rrf_score": 0.016,
        },
    ]

    return advanced


def test_advanced_returns_relevant_document(retriever):
    results = retriever.search("database timeout")

    assert results[0]["id"] == "database.md"


def test_advanced_filters_low_scoring_documents(retriever):
    results = retriever.search("database timeout")

    assert len(results) == 1
    assert results[0]["id"] == "database.md"


def test_advanced_includes_reranking_scores(retriever):
    results = retriever.search("database timeout")

    assert "rerank_score" in results[0]
    assert "semantic_score" in results[0]
    assert "normalized_keyword_score" in results[0]


def test_advanced_includes_relevance_ratio(retriever):
    results = retriever.search("database timeout")

    assert results[0]["relevance_ratio"] == 1.0


def test_advanced_preserves_metadata(retriever):
    results = retriever.search("database timeout")

    assert results[0]["metadata"] == {
        "source": "database.md"
    }

    assert results[0]["text"] == (
        "Database connection timeout"
    )


def test_advanced_preserves_distance(retriever):
    results = retriever.search("database timeout")

    assert results[0]["distance"] == 0.20


def test_advanced_handles_empty_candidates(retriever):
    retriever.hybrid_retriever.search.return_value = []

    assert retriever.search("unrelated query") == []


def test_advanced_passes_retrieval_parameters(retriever):
    retriever.search(
        "database timeout",
        top_k=2,
        candidate_k=5,
        max_distance=0.40,
    )

    retriever.hybrid_retriever.search.assert_called_once_with(
        query="database timeout",
        top_k=5,
        candidate_k=5,
        max_distance=0.40,
    )


def test_advanced_respects_custom_threshold(retriever):
    results = retriever.search(
        "database timeout",
        min_score_ratio=0.50,
    )

    assert len(results) == 2


def test_advanced_respects_top_k(retriever):
    results = retriever.search(
        "database timeout",
        top_k=1,
        min_score_ratio=0.50,
    )

    assert len(results) == 1


def test_advanced_propagates_retrieval_errors(retriever):
    retriever.hybrid_retriever.search.side_effect = (
        RuntimeError("Retrieval unavailable")
    )

    with pytest.raises(
        RuntimeError,
        match="Retrieval unavailable",
    ):
        retriever.search("database timeout")


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5, "3"],
)
def test_advanced_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError, match="top_k"):
        retriever.search(
            "database timeout",
            top_k=top_k,
        )


@pytest.mark.parametrize(
    "candidate_k",
    [0, -1, True, 1.5, "6", 2],
)
def test_advanced_invalid_candidate_k(
    retriever,
    candidate_k,
):
    with pytest.raises(
        ValueError,
        match="candidate_k",
    ):
        retriever.search(
            "database timeout",
            top_k=3,
            candidate_k=candidate_k,
        )
