
"""Challenge-derived regression tests for clause-level grounding."""

from types import SimpleNamespace

import pytest

from evaluation.advanced_diagnostic_grounding_candidate_v2 import (
    current_guidance_categories,
    split_current_clauses,
)


@pytest.mark.parametrize(
    "excerpt,expected",
    [
        (
            "Monitoring confirms that blocking transactions are active.",
            {"blocking"},
        ),
        (
            "Database telemetry reports that current blocking transactions exist.",
            {"blocking"},
        ),
        (
            "Monitoring has not detected blocking transactions.",
            set(),
        ),
        (
            "Yesterday monitoring confirmed blocking transactions.",
            set(),
        ),
        (
            "The endpoint was not migrated.",
            set(),
        ),
        (
            "The endpoint has never been decommissioned.",
            set(),
        ),
        (
            "The endpoint will be retired.",
            set(),
        ),
        (
            "Endpoint migration is planned.",
            set(),
        ),
        (
            "The old endpoint was retired.",
            {"endpoint"},
        ),
        (
            "Current endpoint settings are unknown, although the previous endpoint was working.",
            {"endpoint"},
        ),
        (
            "The endpoint was not migrated; current connection settings are unknown.",
            {"endpoint"},
        ),
        (
            "Previous credential expiry was confirmed, but current credential validity is unknown.",
            {"credential"},
        ),
        (
            "Current endpoint configuration is unknown; authorization is pending.",
            {"endpoint", "approval"},
        ),
        (
            "Current monitoring confirms normal CPU utilization.",
            set(),
        ),
    ],
)
def test_clause_level_categories(excerpt, expected):

    observations = [
        SimpleNamespace(
            source_excerpt=excerpt
        )
    ]

    assert current_guidance_categories(
        observations
    ) == expected


def test_current_and_historical_clauses_separated():

    clauses = split_current_clauses(
        "Current endpoint configuration is unknown, "
        "although the previous endpoint was working."
    )

    assert len(clauses) == 2

    assert "unknown" in clauses[0]
    assert "previous" in clauses[1]
