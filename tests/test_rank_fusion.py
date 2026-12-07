
import pytest

from src.rank_fusion import reciprocal_rank_fusion


def test_rrf_prioritizes_shared_documents():
    semantic = [
        {"id": "database.md"},
        {"id": "network.md"},
    ]

    keyword = [
        {"id": "database.md"},
        {"id": "security.md"},
    ]

    results = reciprocal_rank_fusion(
        [semantic, keyword]
    )

    assert results[0]["id"] == "database.md"
    assert results[0]["rrf_score"] == pytest.approx(2 / 61)


def test_rrf_combines_unique_documents():
    results = reciprocal_rank_fusion(
        [
            [{"id": "database.md"}],
            [{"id": "network.md"}],
        ]
    )

    assert {doc["id"] for doc in results} == {
        "database.md",
        "network.md",
    }


def test_rrf_prevents_duplicate_scoring():
    results = reciprocal_rank_fusion(
        [
            [
                {"id": "database.md"},
                {"id": "database.md"},
            ]
        ]
    )

    assert len(results) == 1
    assert results[0]["rrf_score"] == pytest.approx(1 / 61)


def test_rrf_preserves_retrieval_scores():
    semantic = [
        {
            "id": "database.md",
            "distance": 0.20,
            "text": "Database connection failure",
            "metadata": {"source": "database.md"},
        }
    ]

    keyword = [
        {
            "id": "database.md",
            "keyword_score": 4.5,
        }
    ]

    results = reciprocal_rank_fusion(
        [semantic, keyword]
    )

    assert results[0]["distance"] == 0.20
    assert results[0]["keyword_score"] == 4.5
    assert results[0]["text"] == "Database connection failure"
    assert results[0]["metadata"]["source"] == "database.md"


def test_rrf_respects_top_k():
    results = reciprocal_rank_fusion(
        [
            [
                {"id": "a.md"},
                {"id": "b.md"},
                {"id": "c.md"},
            ]
        ],
        top_k=2,
    )

    assert len(results) == 2


def test_rrf_empty_input():
    assert reciprocal_rank_fusion([]) == []


def test_rrf_empty_rankings():
    assert reciprocal_rank_fusion([[], []]) == []


def test_rrf_deterministic_tie_breaking():
    results = reciprocal_rank_fusion(
        [
            [{"id": "b.md"}],
            [{"id": "a.md"}],
        ]
    )

    assert [doc["id"] for doc in results] == [
        "a.md",
        "b.md",
    ]


def test_rrf_does_not_modify_input():
    original = [{"id": "database.md"}]

    reciprocal_rank_fusion([original])

    assert original == [{"id": "database.md"}]


def test_rrf_custom_k():
    results = reciprocal_rank_fusion(
        [[{"id": "database.md"}]],
        k=10,
    )

    assert results[0]["rrf_score"] == pytest.approx(1 / 11)


@pytest.mark.parametrize(
    "k",
    [0, -1, True, 1.5, "60"],
)
def test_rrf_invalid_k(k):
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion([], k=k)


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5, "3"],
)
def test_rrf_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        reciprocal_rank_fusion([], top_k=top_k)
