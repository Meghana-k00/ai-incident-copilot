"""Tests for the offline runbook answerability candidate."""

from copy import deepcopy

import pytest

from evaluation.advanced_rag_answerability_candidate import (
    classify_runbook_query,
    filter_runbook_answerability,
)


@pytest.mark.parametrize("query", [
    "What is the configured session duration in our system?",
    "Provide the exact approved backup retention period.",
    "List the actual router addresses in our network.",
    "What is the current production request rate?",
    "Tell me the exact deployed version of our application.",
    "Show the approved monthly infrastructure budget for our company.",
    "What is the direct telephone number of our security manager?",
    "How many connections are currently configured in our environment?",
    "Which version is currently deployed in production?",
    "Please provide the actual assigned capacity for our tenant.",
    "What is the exact configured retry limit?",
    "Incident: Token settings\nDescription: What is our configured token lifetime?",
])
def test_clear_operational_facts_rejected(query):
    assert classify_runbook_query(query) == "operational_fact_only"

    assert filter_runbook_answerability(
        query, [{"id": "runbook"}]
    ) == []


@pytest.mark.parametrize("query", [
    "Database connection requests are timing out.",
    "What diagnostic checks should we perform?",
    "How can we verify the configured token lifetime?",
    "What is the typical lifetime of an access token?",
    "Provide troubleshooting steps for our production database.",
    "Show recommended checks for current memory pressure.",
    "What is the exact meaning of token expiration?",
    "Explain how to verify current production connection settings.",
    "What is the exact configured limit, and how should we investigate failures?",
    "Provide the actual configured threshold and investigate possible timeouts.",
    "Our production service is failing after its configuration changed.",
    "Incident: Authentication failures\nDescription: What is our configured token lifetime?",
    "What is an authentication token?",
    "Review the current application deployment configuration.",
])
def test_diagnostic_and_ambiguous_queries_preserved(query):
    assert classify_runbook_query(query) == "preserve_retrieval"

    documents = [{"id": "runbook"}]

    assert filter_runbook_answerability(
        query, documents
    ) == documents


@pytest.mark.parametrize("query", [None, "", " ", 42])
def test_invalid_query_rejected(query):
    with pytest.raises(ValueError):
        classify_runbook_query(query)


def test_preserves_ranking_metadata_and_input():
    documents = [
        {
            "id": "first",
            "text": "Review current technical evidence.",
            "metadata": {"source": "example"},
            "rerank_score": 0.91,
        },
        {
            "id": "second",
            "rerank_score": 0.82,
        },
    ]

    original = deepcopy(documents)

    result = filter_runbook_answerability(
        "Application request failures",
        documents,
    )

    assert result == original
    assert result is not documents
    assert documents == original


def test_rejection_does_not_mutate_documents():
    documents = [{"id": "example"}]

    result = filter_runbook_answerability(
        "What is our exact configured operational limit?",
        documents,
    )

    assert result == []
    assert documents == [{"id": "example"}]


def test_empty_document_list():
    assert filter_runbook_answerability(
        "Database failure",
        [],
    ) == []


def test_invalid_document_collection():
    with pytest.raises(ValueError):
        filter_runbook_answerability(
            "Database failure",
            None,
        )
