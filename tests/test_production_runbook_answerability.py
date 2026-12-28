"""Production runbook answerability integration tests."""

import copy
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.advanced_retrieval import AdvancedRetriever
from src.investigation import retrieve_knowledge_node
from src.runbook_answerability import (
    classify_runbook_query,
    filter_runbook_answerability,
)


ROOT = Path(__file__).resolve().parents[1]

DATASET = json.loads(
    (
        ROOT
        / "evaluation/datasets/"
          "rag_answerability_challenge_cases.json"
    ).read_text()
)

if isinstance(DATASET, dict):
    DATASET = DATASET["cases"]


FACT_QUERY = (
    "What is the exact configured authentication "
    "token lifetime in minutes for our production "
    "identity provider?"
)


MIXED_QUERY = (
    "What is our current retry count and what is "
    "the possible cause of repeated connection failures?"
)


@pytest.fixture
def documents():
    return [
        {
            "id": "authentication_incidents.md",
            "text": "Investigate token expiry and validation.",
            "metadata": {
                "source": "authentication_incidents.md",
            },
            "distance": 0.18,
        },
        {
            "id": "database_incidents.md",
            "text": "Check database connection pool utilization.",
            "metadata": {
                "source": "database_incidents.md",
            },
            "distance": 0.22,
        },
    ]


@pytest.fixture
def advanced(documents):
    retriever = AdvancedRetriever(MagicMock())
    retriever.search = MagicMock(
        return_value=documents,
    )
    return retriever


def make_state(
    retriever,
    description,
    title="Ad hoc investigation",
    synthetic=True,
):
    return {
        "context": {
            "incident_id": 1,
            "title": title,
            "description": description,
            "severity": "medium",
            "service_name": "authentication",
            "status": "open",
            "metadata_is_synthetic": synthetic,
        },
        "retriever": retriever,
        "request_id": "runbook-unit-test",
    }


@pytest.mark.parametrize(
    "case",
    DATASET,
    ids=[case["case_id"] for case in DATASET],
)
def test_production_challenge_case(case, documents):
    original = copy.deepcopy(documents)

    actual = classify_runbook_query(case["query"])

    assert actual == case["expected_intent"]

    result = filter_runbook_answerability(
        case["query"],
        documents,
    )

    if actual == "operational_fact_only":
        assert result == []
    else:
        assert result == documents

    assert documents == original


@pytest.mark.parametrize(
    "case",
    DATASET,
    ids=[case["case_id"] for case in DATASET],
)
def test_integrated_challenge_case(
    case,
    advanced,
    documents,
):
    original = copy.deepcopy(documents)

    result = retrieve_knowledge_node(
        make_state(advanced, case["query"])
    )

    if case["expected_intent"] == "operational_fact_only":
        assert result["retrieved_documents"] == []
    else:
        assert result["retrieved_documents"] == documents

    advanced.search.assert_called_once_with(
        case["query"],
        top_k=3,
        candidate_k=6,
        max_distance=0.35,
        min_score_ratio=0.80,
    )

    assert documents == original


def test_fact_only_retrieval_rejected(advanced):
    result = retrieve_knowledge_node(
        make_state(advanced, FACT_QUERY)
    )

    assert result["retrieved_documents"] == []


def test_mixed_diagnostic_retrieval_preserved(
    advanced,
    documents,
):
    result = retrieve_knowledge_node(
        make_state(advanced, MIXED_QUERY)
    )

    assert result["retrieved_documents"] == documents


def test_current_incident_retrieval_preserved(
    advanced,
    documents,
):
    result = retrieve_knowledge_node(
        make_state(
            advanced,
            "Authentication requests fail intermittently. "
            "Which diagnostic checks are appropriate?",
            title="Authentication service incident",
            synthetic=False,
        )
    )

    assert result["retrieved_documents"] == documents


def test_retrieval_rank_and_metadata_preserved(
    advanced,
    documents,
):
    result = retrieve_knowledge_node(
        make_state(
            advanced,
            "Investigate repeated database timeouts.",
        )
    )

    assert result["retrieved_documents"] == documents
    assert [
        item["id"]
        for item in result["retrieved_documents"]
    ] == [
        item["id"]
        for item in documents
    ]


def test_legacy_retriever_contract_preserved(documents):
    retriever = MagicMock()
    retriever.search.return_value = documents

    result = retrieve_knowledge_node(
        make_state(retriever, FACT_QUERY)
    )

    assert result["retrieved_documents"] == documents

    retriever.search.assert_called_once_with(
        "Incident: Ad hoc investigation\n"
        f"Description: {FACT_QUERY}",
        top_k=3,
        max_distance=0.25,
    )


def test_empty_retrieval_preserved(advanced):
    advanced.search.return_value = []

    result = retrieve_knowledge_node(
        make_state(
            advanced,
            "Investigate database timeouts.",
        )
    )

    assert result["retrieved_documents"] == []


def test_fact_request_does_not_hide_retrieval_error(
    advanced,
):
    advanced.search.side_effect = RuntimeError(
        "Retrieval unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Retrieval unavailable",
    ):
        retrieve_knowledge_node(
            make_state(advanced, FACT_QUERY)
        )


def test_generic_advanced_default_unchanged():
    retriever = AdvancedRetriever(MagicMock())
    retriever.hybrid_retriever = MagicMock()
    retriever.hybrid_retriever.search.return_value = []

    assert retriever.search("database timeout") == []

    retriever.hybrid_retriever.search.assert_called_once_with(
        query="database timeout",
        top_k=6,
        candidate_k=6,
        max_distance=0.43,
    )


def test_explicit_custom_distance_unchanged():
    retriever = AdvancedRetriever(MagicMock())
    retriever.hybrid_retriever = MagicMock()
    retriever.hybrid_retriever.search.return_value = []

    retriever.search(
        "database timeout",
        max_distance=0.40,
    )

    retriever.hybrid_retriever.search.assert_called_once_with(
        query="database timeout",
        top_k=6,
        candidate_k=6,
        max_distance=0.40,
    )


@pytest.mark.parametrize(
    "synthetic_title",
    [
        "Ad hoc investigation",
        "Synthetic incident metadata",
        "Unrelated historical information",
    ],
)
def test_synthetic_title_excluded_from_embedding_query(
    advanced,
    documents,
    synthetic_title,
):
    description = "Investigate database connection timeouts."

    result = retrieve_knowledge_node(
        make_state(
            advanced,
            description,
            title=synthetic_title,
            synthetic=True,
        )
    )

    advanced.search.assert_called_once_with(
        description,
        top_k=3,
        candidate_k=6,
        max_distance=0.35,
        min_score_ratio=0.80,
    )

    assert result["retrieved_documents"] == documents


def test_genuine_title_preserved_in_embedding_query(
    advanced,
    documents,
):
    title = "Database connection incident"

    description = (
        "Connections fail and pool utilization is high."
    )

    result = retrieve_knowledge_node(
        make_state(
            advanced,
            description,
            title=title,
            synthetic=False,
        )
    )

    advanced.search.assert_called_once_with(
        f"Incident: {title}\n"
        f"Description: {description}",
        top_k=3,
        candidate_k=6,
        max_distance=0.35,
        min_score_ratio=0.80,
    )

    assert result["retrieved_documents"] == documents
