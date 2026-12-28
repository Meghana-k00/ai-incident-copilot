
import pytest

from src.reranking import rerank_documents


@pytest.fixture
def documents():
    return [
        {
            "id": "database.md",
            "distance": 0.2126,
            "keyword_score": 1.8045,
            "rrf_score": 0.03252,
            "text": "Database connection timeout",
            "metadata": {"source": "database.md"},
        },
        {
            "id": "network.md",
            "distance": 0.3770,
            "keyword_score": 2.0301,
            "rrf_score": 0.03202,
        },
        {
            "id": "application.md",
            "distance": 0.2506,
            "keyword_score": 1.6027,
            "rrf_score": 0.03200,
        },
    ]


def test_reranking_corrects_document_order(documents):
    results = rerank_documents(documents)

    assert [doc["id"] for doc in results] == [
        "database.md",
        "application.md",
        "network.md",
    ]


def test_reranking_calculates_weighted_score():
    documents = [
        {
            "id": "database.md",
            "distance": 0.20,
            "keyword_score": 4.0,
            "rrf_score": 0.03,
        }
    ]

    results = rerank_documents(documents)

    expected = (
        0.70 * 0.80
        + 0.15 * 1.0
        + 0.15 * 1.0
    )

    assert results[0]["rerank_score"] == pytest.approx(
        expected
    )


def test_reranking_normalizes_keyword_scores(documents):
    results = rerank_documents(documents)

    scores = {
        doc["id"]: doc["normalized_keyword_score"]
        for doc in results
    }

    assert scores["network.md"] == pytest.approx(1.0)

    assert scores["database.md"] == pytest.approx(
        1.8045 / 2.0301
    )


def test_reranking_normalizes_rrf_scores(documents):
    results = rerank_documents(documents)

    assert results[0]["normalized_rrf_score"] == (
        pytest.approx(1.0)
    )


def test_reranking_preserves_metadata(documents):
    results = rerank_documents(documents)

    assert results[0]["metadata"] == {
        "source": "database.md"
    }

    assert results[0]["text"] == (
        "Database connection timeout"
    )


def test_reranking_preserves_distance(documents):
    results = rerank_documents(documents)

    assert results[0]["distance"] == 0.2126


def test_reranking_respects_top_k(documents):
    results = rerank_documents(documents, top_k=2)

    assert len(results) == 2


def test_reranking_empty_input():
    assert rerank_documents([]) == []


def test_reranking_handles_missing_optional_scores():
    documents = [
        {
            "id": "database.md",
            "distance": 0.20,
        }
    ]

    results = rerank_documents(documents)

    assert results[0]["normalized_keyword_score"] == 0
    assert results[0]["normalized_rrf_score"] == 0

    assert results[0]["rerank_score"] == pytest.approx(
        0.56
    )


def test_reranking_handles_zero_scores():
    documents = [
        {
            "id": "database.md",
            "distance": 0.30,
            "keyword_score": 0.0,
            "rrf_score": 0.0,
        }
    ]

    results = rerank_documents(documents)

    assert results[0]["rerank_score"] == pytest.approx(
        0.49
    )


def test_reranking_deterministic_tie_breaking():
    documents = [
        {"id": "b.md", "distance": 0.20},
        {"id": "a.md", "distance": 0.20},
    ]

    results = rerank_documents(documents)

    assert [doc["id"] for doc in results] == [
        "a.md",
        "b.md",
    ]


def test_reranking_does_not_modify_input(documents):
    original = [doc.copy() for doc in documents]

    rerank_documents(documents)

    assert documents == original


def test_reranking_scores_within_expected_range(documents):
    results = rerank_documents(documents)

    assert all(
        0 <= doc["rerank_score"] <= 1
        for doc in results
    )


@pytest.mark.parametrize(
    "distance, expected",
    [
        (0.0, 1.0),
        (1.0, 0.0),
        (1.5, 0.0),
        (-0.2, 1.0),
    ],
)
def test_reranking_clamps_semantic_score(
    distance,
    expected,
):
    results = rerank_documents(
        [{"id": "test.md", "distance": distance}]
    )

    assert results[0]["semantic_score"] == expected


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5, "3"],
)
def test_reranking_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        rerank_documents([], top_k=top_k)
