
import pytest

from src.keyword_retrieval import (
    KeywordRetriever,
    tokenize,
)


@pytest.fixture
def documents():
    return [
        {
            "id": "database.md",
            "text": "Database connection timeout failed queries",
            "metadata": {"source": "database.md"},
        },
        {
            "id": "network.md",
            "text": "DNS resolution network connectivity failure",
            "metadata": {"source": "network.md"},
        },
        {
            "id": "resource.md",
            "text": "CPU memory resource exhaustion",
            "metadata": {"source": "resource.md"},
        },
    ]


def test_tokenize_normalizes_text():
    assert tokenize("HTTP 401: Login Failed!") == [
        "http", "401", "login", "failed"
    ]


def test_keyword_search_returns_relevant_document(documents):
    retriever = KeywordRetriever(documents)

    results = retriever.search(
        "database connection timeout",
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["id"] == "database.md"
    assert results[0]["keyword_score"] > 0


def test_keyword_search_preserves_metadata(documents):
    retriever = KeywordRetriever(documents)

    results = retriever.search("database")

    assert results[0]["metadata"] == {
        "source": "database.md"
    }


def test_keyword_search_rejects_unrelated_query(documents):
    retriever = KeywordRetriever(documents)

    assert retriever.search("chocolate cake") == []


def test_keyword_search_empty_collection():
    retriever = KeywordRetriever([])

    assert retriever.search("database") == []


def test_keyword_search_punctuation_only(documents):
    retriever = KeywordRetriever(documents)

    assert retriever.search("!!!") == []


@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123],
)
def test_keyword_search_invalid_query(documents, query):
    retriever = KeywordRetriever(documents)

    with pytest.raises(ValueError, match="query"):
        retriever.search(query)


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5, "3"],
)
def test_keyword_search_invalid_top_k(documents, top_k):
    retriever = KeywordRetriever(documents)

    with pytest.raises(ValueError, match="top_k"):
        retriever.search("database", top_k=top_k)


def test_keyword_search_respects_top_k(documents):
    retriever = KeywordRetriever(documents)

    results = retriever.search(
        "database network memory",
        top_k=2,
    )

    assert len(results) == 2
