"""Retrieval and document ingestion resource protection."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import retrieval


@pytest.fixture
def retriever():
    candidates = [
        cls
        for cls in vars(retrieval).values()
        if isinstance(cls, type)
        and cls.__module__ == retrieval.__name__
        and callable(getattr(cls, "search", None))
        and callable(getattr(cls, "add_documents", None))
    ]

    assert len(candidates) == 1

    cls = candidates[0]

    collection = Mock()
    collection.count.return_value = 100
    collection.name = "test_knowledge"

    collection.query.return_value = {
        "ids": [["doc-1"]],
        "documents": [["Database incident"]],
        "metadatas": [[{"source": "test"}]],
        "distances": [[0.1]],
    }

    instance = SimpleNamespace(
        collection=collection,
        _embed=Mock(return_value=[0.1, 0.2, 0.3]),
    )

    instance.search = cls.search.__get__(instance)
    instance.add_documents = cls.add_documents.__get__(instance)

    return instance


def make_document(**changes):
    document = {
        "id": "doc-1",
        "text": "Database connection incident",
        "metadata": {"source": "test"},
    }

    document.update(changes)
    return document


@pytest.mark.parametrize(
    "name,expected",
    [
        ("MAX_RETRIEVAL_TOP_K", 20),
        ("MAX_RETRIEVAL_QUERY_LENGTH", 30000),
        ("MAX_DOCUMENT_BATCH_SIZE", 50),
        ("MAX_DOCUMENT_ID_LENGTH", 500),
        ("MAX_DOCUMENT_TEXT_LENGTH", 20000),
        ("MAX_DOCUMENT_METADATA_ENTRIES", 20),
        ("MAX_METADATA_KEY_LENGTH", 100),
        ("MAX_METADATA_VALUE_LENGTH", 2000),
    ],
)
def test_resource_configuration(name, expected):
    assert getattr(retrieval, name) == expected


@pytest.mark.parametrize("top_k", [21, 100, 1000000])
def test_excessive_top_k_rejected(retriever, top_k):
    with pytest.raises(ValueError, match="permitted maximum"):
        retriever.search("Database incident", top_k=top_k)

    retriever._embed.assert_not_called()
    retriever.collection.count.assert_not_called()
    retriever.collection.query.assert_not_called()


@pytest.mark.parametrize("top_k", [1, 20])
def test_valid_top_k_boundary(retriever, top_k):
    result = retriever.search(
        "Database incident",
        top_k=top_k,
    )

    assert len(result) == 1

    assert (
        retriever.collection.query.call_args.kwargs["n_results"]
        == top_k
    )


def test_oversized_search_query(retriever):
    with pytest.raises(ValueError, match="permitted length"):
        retriever.search("x" * 30001)

    retriever._embed.assert_not_called()
    retriever.collection.count.assert_not_called()
    retriever.collection.query.assert_not_called()


def test_exact_search_query_boundary(retriever):
    query = "x" * 30000

    result = retriever.search(query)

    assert len(result) == 1
    retriever._embed.assert_called_once_with(query)


def test_collection_count_boundary(retriever):
    retriever.collection.count.return_value = 2

    retriever.search("Database incident", top_k=20)

    assert (
        retriever.collection.query.call_args.kwargs["n_results"]
        == 2
    )


def test_oversized_document_batch(retriever):
    documents = [
        make_document(id=f"doc-{index}")
        for index in range(51)
    ]

    with pytest.raises(ValueError, match="permitted size"):
        retriever.add_documents(documents)

    retriever._embed.assert_not_called()
    retriever.collection.upsert.assert_not_called()


def test_exact_document_batch_boundary(retriever):
    documents = [
        make_document(id=f"doc-{index}")
        for index in range(50)
    ]

    assert retriever.add_documents(documents) == 50
    assert retriever._embed.call_count == 50

    retriever.collection.upsert.assert_called_once()

    assert len(
        retriever.collection.upsert.call_args.kwargs["ids"]
    ) == 50


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "x" * 501},
        {"text": "x" * 20001},
        {"metadata": {
            f"key-{index}": "value"
            for index in range(21)
        }},
        {"metadata": {"x" * 101: "value"}},
        {"metadata": {"source": "x" * 2001}},
    ],
)
def test_oversized_document_fields(retriever, changes):
    with pytest.raises(ValueError, match="permitted"):
        retriever.add_documents([
            make_document(**changes)
        ])

    retriever._embed.assert_not_called()
    retriever.collection.upsert.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "x" * 500},
        {"text": "x" * 20000},
        {"metadata": {
            f"key-{index}": "value"
            for index in range(20)
        }},
        {"metadata": {"x" * 100: "value"}},
        {"metadata": {"source": "x" * 2000}},
    ],
)
def test_exact_document_field_boundaries(retriever, changes):
    assert retriever.add_documents([
        make_document(**changes)
    ]) == 1

    retriever._embed.assert_called_once()
    retriever.collection.upsert.assert_called_once()


def test_invalid_later_document_prevents_all_embeddings(retriever):
    documents = [
        make_document(id="valid"),
        make_document(id="invalid", text="x" * 20001),
    ]

    with pytest.raises(ValueError):
        retriever.add_documents(documents)

    retriever._embed.assert_not_called()
    retriever.collection.upsert.assert_not_called()


def test_empty_batch_preserved(retriever):
    assert retriever.add_documents([]) == 0

    retriever._embed.assert_not_called()
    retriever.collection.upsert.assert_not_called()


def test_search_recovery_after_rejection(retriever):
    with pytest.raises(ValueError):
        retriever.search("Database incident", top_k=21)

    result = retriever.search("Database incident", top_k=3)

    assert len(result) == 1
    retriever._embed.assert_called_once()
    retriever.collection.query.assert_called_once()


def test_ingestion_recovery_after_rejection(retriever):
    with pytest.raises(ValueError):
        retriever.add_documents([
            make_document(text="x" * 20001)
        ])

    assert retriever.add_documents([
        make_document()
    ]) == 1

    retriever._embed.assert_called_once()
    retriever.collection.upsert.assert_called_once()


def test_resource_error_does_not_expose_document(retriever):
    marker = "internal-sensitive-document"

    with pytest.raises(ValueError) as captured:
        retriever.add_documents([
            make_document(text=marker + "x" * 20000)
        ])

    assert marker not in str(captured.value)
    retriever._embed.assert_not_called()
    retriever.collection.upsert.assert_not_called()
