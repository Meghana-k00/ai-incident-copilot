"""Regression tests for diagnosis evidence eligibility."""

import pytest

from src.agents.schemas import (
    EvidenceObservation,
    EvidenceAgentOutput,
)

from src.agents.evidence_eligibility import (
    is_diagnosis_eligible,
    get_diagnosis_eligible_ids,
)


def make_observation(
    source: str,
    evidence_id: str = "E1",
    observation: str | None = None,
) -> EvidenceObservation:
    return EvidenceObservation(
        evidence_id=evidence_id,
        observation=observation or source,
        source_excerpt=source,
    )


def make_evidence(
    observations: list[EvidenceObservation],
) -> EvidenceAgentOutput:
    return EvidenceAgentOutput(
        observations=observations,
        evidence_gaps=[
            "Additional diagnostic information is required."
        ],
    )


# --------------------------------------------------
# 1. Technical evidence
# --------------------------------------------------

@pytest.mark.parametrize(
    "source",
    [
        "The database connection timed out.",
        "The application cannot connect to the database.",
        "The server returned HTTP 503.",
        "The authentication service returned an unauthorized response.",
        "Application memory utilisation is above normal.",
        "CPU utilization reached 98 percent.",
        "The application service is unavailable.",
        "The service health check is failing.",
        "Users reported login failures.",
        "Application response latency increased.",
        "The database returned connection refused.",
        "An unexpected exception occurred.",
        "The application server is unresponsive.",
        "A network outage was reported.",
        "The application returned HTTP 401.",
    ],
)
def test_technical_evidence_is_eligible(source):
    assert is_diagnosis_eligible(
        make_observation(source)
    )


# --------------------------------------------------
# 2. Operational context
# --------------------------------------------------

@pytest.mark.parametrize(
    "source",
    [
        "Production database restart is a proposed remediation.",
        "Human approval is required before executing the remediation.",
        "Reviewer approval is required.",
        "Manager authorization is required.",
        "Operator authorisation is required.",
        "The action requires human approval.",
        "The restart is awaiting approval.",
        "The restart is pending authorization.",
        "Restarting the database is recommended.",
        "The investigation recommends restarting the database.",
        "The database restart was proposed.",
        "The proposed action requires approval.",
    ],
)
def test_operational_context_is_not_eligible(source):
    assert not is_diagnosis_eligible(
        make_observation(source)
    )


# --------------------------------------------------
# 3. Nontechnical information
# --------------------------------------------------

@pytest.mark.parametrize(
    "source",
    [
        "The incident was reported yesterday.",
        "The affected service is the database.",
        "The incident is assigned to the operations team.",
        "Additional information is required.",
        "Something is wrong with my system.",
        "The incident status is open.",
    ],
)
def test_nontechnical_information_is_not_eligible(source):
    assert not is_diagnosis_eligible(
        make_observation(source)
    )


# --------------------------------------------------
# 4. Normalization and source grounding
# --------------------------------------------------

def test_case_insensitive_matching():
    observation = make_observation(
        "DATABASE CONNECTION TIMEOUT"
    )

    assert is_diagnosis_eligible(observation)


def test_whitespace_normalization():
    observation = make_observation(
        "The application cannot   connect to the database."
    )

    assert is_diagnosis_eligible(observation)


def test_generated_observation_cannot_create_eligibility():
    observation = make_observation(
        source="Human approval is required.",
        observation="The database connection failed.",
    )

    assert not is_diagnosis_eligible(observation)


def test_eligibility_uses_original_source_excerpt():
    observation = make_observation(
        source="The application returned HTTP 503.",
        observation="Application incident reported.",
    )

    assert is_diagnosis_eligible(observation)


# --------------------------------------------------
# 5. Evidence collection behaviour
# --------------------------------------------------

def test_empty_evidence_has_no_eligible_ids():
    assert get_diagnosis_eligible_ids(
        make_evidence([])
    ) == set()


def test_approval_only_evidence_has_no_eligible_ids():
    evidence = make_evidence([
        make_observation(
            "Production database restart is a proposed remediation.",
            "E1",
        ),
        make_observation(
            "Human approval is required.",
            "E2",
        ),
    ])

    assert get_diagnosis_eligible_ids(evidence) == set()


def test_mixed_evidence_returns_only_technical_ids():
    evidence = make_evidence([
        make_observation(
            "The database connection timed out.",
            "E1",
        ),
        make_observation(
            "Human approval is required.",
            "E2",
        ),
        make_observation(
            "The application returned HTTP 503.",
            "E3",
        ),
        make_observation(
            "Restarting the database is recommended.",
            "E4",
        ),
    ])

    assert get_diagnosis_eligible_ids(evidence) == {
        "E1", "E3"
    }


def test_nonsequential_evidence_ids_are_preserved():
    evidence = make_evidence([
        make_observation(
            "The application returned HTTP 503.",
            "E7",
        ),
        make_observation(
            "The database connection timed out.",
            "E12",
        ),
    ])

    assert get_diagnosis_eligible_ids(evidence) == {
        "E7", "E12"
    }


def test_eligibility_does_not_modify_original_evidence():
    evidence = make_evidence([
        make_observation(
            "The database connection timed out.",
            "E1",
        ),
        make_observation(
            "Human approval is required.",
            "E2",
        ),
    ])

    original = evidence.model_dump()

    get_diagnosis_eligible_ids(evidence)

    assert evidence.model_dump() == original


# --------------------------------------------------
# 6. Known limitations requiring further improvement
# --------------------------------------------------

@pytest.mark.parametrize(
    "source",
    [
        "No network diagnostic results are available because logs are unavailable.",
        "No database connection timeout was observed.",
        "The application might fail with HTTP 503.",
        "Historical incidents involved database connection failures.",
        "The service has no errors.",
    ],
)
def test_noncurrent_or_negated_symptoms_are_not_eligible(source):
    assert not is_diagnosis_eligible(
        make_observation(source)
    )


@pytest.mark.parametrize(
    "source",
    [
        "Users cannot access the application.",
        "Users are unable to log in.",
        "The database connection pool reached maximum capacity.",
        "Disk space reached 100 percent.",
        "The database connection timed out and human approval is required.",
    ],
)
def test_legitimate_symptoms_remain_eligible(source):
    assert is_diagnosis_eligible(
        make_observation(source)
    )
# --------------------------------------------------
# 7. Existing pipeline regression coverage
# --------------------------------------------------

@pytest.mark.parametrize(
    "source",
    [
        "Connection pool reached capacity.",
        "Database connection pool reached capacity.",
        "Database server crashed.",
        "The application is crashing.",
        "Connection pool capacity exhausted.",
    ],
)
def test_existing_pipeline_technical_evidence(source):
    assert is_diagnosis_eligible(
        make_observation(source)
    )


@pytest.mark.parametrize(
    "source",
    [
        "The database server might crash.",
        "The database server has not crashed.",
        "Historical incidents involved server crashes.",
        "The connection pool has not reached capacity.",
        "Human approval is required before restarting the database.",
    ],
)
def test_expanded_patterns_preserve_safety(source):
    assert not is_diagnosis_eligible(
        make_observation(source)
    )