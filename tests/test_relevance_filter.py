
import pytest

from src.relevance_filter import filter_relevant_documents


@pytest.fixture
def documents():
    return [
        {
            "id": "resource.md",
            "rerank_score": 0.8281,
            "distance": 0.2456,
            "metadata": {"source": "resource.md"},
        },
        {
            "id": "application.md",
            "rerank_score": 0.6867,
            "distance": 0.2626,
        },
        {
            "id": "database.md",
            "rerank_score": 0.6331,
            "distance": 0.3854,
        },
    ]


def test_filter_retains_relevant_documents(documents):
    results = filter_relevant_documents(documents)

    assert [doc["id"] for doc in results] == [
        "resource.md",
        "application.md",
    ]


def test_filter_removes_low_scoring_documents(documents):
    results = filter_relevant_documents(documents)

    assert "database.md" not in [
        doc["id"] for doc in results
    ]


def test_filter_calculates_relevance_ratio(documents):
    results = filter_relevant_documents(documents)

    assert results[0]["relevance_ratio"] == 1.0

    assert results[1]["relevance_ratio"] == pytest.approx(
        0.6867 / 0.8281
    )


def test_filter_preserves_metadata(documents):
    results = filter_relevant_documents(documents)

    assert results[0]["metadata"] == {
        "source": "resource.md"
    }


def test_filter_preserves_distance(documents):
    results = filter_relevant_documents(documents)

    assert results[0]["distance"] == 0.2456


def test_filter_respects_top_k(documents):
    results = filter_relevant_documents(
        documents,
        top_k=1,
    )

    assert len(results) == 1


def test_filter_empty_input():
    assert filter_relevant_documents([]) == []


def test_filter_handles_zero_scores():
    documents = [
        {"id": "a.md", "rerank_score": 0.0},
        {"id": "b.md", "rerank_score": 0.0},
    ]

    assert filter_relevant_documents(documents) == []


def test_filter_handles_negative_scores():
    documents = [
        {"id": "a.md", "rerank_score": -0.1},
        {"id": "b.md", "rerank_score": -0.2},
    ]

    assert filter_relevant_documents(documents) == []


def test_filter_handles_unsorted_input(documents):
    results = filter_relevant_documents(
        list(reversed(documents))
    )

    assert results[0]["id"] == "resource.md"


def test_filter_includes_threshold_boundary():
    documents = [
        {"id": "a.md", "rerank_score": 1.0},
        {"id": "b.md", "rerank_score": 0.80},
        {"id": "c.md", "rerank_score": 0.79},
    ]

    results = filter_relevant_documents(
        documents,
        min_score_ratio=0.80,
    )

    assert [doc["id"] for doc in results] == [
        "a.md",
        "b.md",
    ]


def test_filter_custom_threshold(documents):
    results = filter_relevant_documents(
        documents,
        min_score_ratio=0.95,
    )

    assert len(results) == 1
    assert results[0]["id"] == "resource.md"


def test_filter_deterministic_tie_breaking():
    documents = [
        {"id": "b.md", "rerank_score": 0.8},
        {"id": "a.md", "rerank_score": 0.8},
    ]

    results = filter_relevant_documents(documents)

    assert [doc["id"] for doc in results] == [
        "a.md",
        "b.md",
    ]


def test_filter_does_not_modify_input(documents):
    original = [doc.copy() for doc in documents]

    filter_relevant_documents(documents)

    assert documents == original


@pytest.mark.parametrize(
    "min_score_ratio",
    [
        0,
        -0.1,
        1.1,
        True,
        "0.8",
        None,
        float("nan"),
        float("inf"),
    ],
)
def test_filter_invalid_threshold(min_score_ratio):
    with pytest.raises(
        ValueError,
        match="min_score_ratio",
    ):
        filter_relevant_documents(
            [],
            min_score_ratio=min_score_ratio,
        )


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5, "3"],
)
def test_filter_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        filter_relevant_documents([], top_k=top_k)
