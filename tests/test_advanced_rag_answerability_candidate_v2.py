"""Version 2 runbook answerability tests."""

import pytest

from evaluation.advanced_rag_answerability_candidate_v2 import (
    classify_runbook_query,
    filter_runbook_answerability,
)


@pytest.mark.parametrize("query", [
    "Provide the approved service capacity limit.",
    "What is the approved annual resource allocation?",
    "Could you provide the current configured retry count?",
    "Would you please list our actual gateway addresses?",
    "For our production environment, show the exact deployed version.",
    "Within our tenant, provide the actual assigned storage quota.",
])
def test_extended_fact_request_patterns(query):
    assert classify_runbook_query(query) == "operational_fact_only"


@pytest.mark.parametrize("query", [
    "What is our configured limit and what is the possible cause of failures?",
    "What is our current capacity and what are the likely reasons for timeouts?",
    "Could you explain how to verify production limits?",
    "Could you tell me how to inspect the configured session settings?",
    "For our production environment, provide troubleshooting steps.",
    "What is the approved procedure for investigating failures?",
    "What is the typical recommended resource allocation?",
    "What is the root cause of database connection failures?",
])
def test_extended_diagnostic_preservation(query):
    assert classify_runbook_query(query) == "preserve_retrieval"


def test_wrapped_fact_request():
    assert classify_runbook_query(
        "Incident: Capacity lookup\n"
        "Description: What is the approved resource quota?"
    ) == "operational_fact_only"


def test_wrapped_incident_preserved():
    assert classify_runbook_query(
        "Incident: Database connection timeouts\n"
        "Description: What is the approved resource quota?"
    ) == "preserve_retrieval"


def test_document_identity_preserved():
    documents = [
        {"id": "first", "rerank_score": 0.7},
        {"id": "second", "rerank_score": 0.6},
    ]

    result = filter_runbook_answerability(
        "How should the current service failure be investigated?",
        documents,
    )

    assert result == documents
    assert result is not documents


def test_rejected_documents_not_mutated():
    documents = [{"id": "first"}]

    assert filter_runbook_answerability(
        "Provide the approved operating budget.",
        documents,
    ) == []

    assert documents == [{"id": "first"}]
