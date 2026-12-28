"""Tests for lexical remediation guardrails."""

import pytest

from src.agents.semantic_validation import (
    is_diagnostic_only,
    filter_remediation_suggestions,
)

from src.agents.schemas import (
    RemediationAgentOutput,
    RemediationSuggestion,
)


@pytest.mark.parametrize(
    "recommendation",
    [
        "Verify active connection duration.",
        "Inspect database connection release metrics.",
        "Investigate application response latency.",
        "Check network connectivity.",
        "Monitor CPU utilization.",
        "Examine authentication logs.",
        "Diagnose application failures.",
        "Determine the cause of memory exhaustion.",
        "Confirm whether connection leaks exist.",
        "Assess disk utilization.",
        "Analyze failed authentication attempts.",
        "Measure network packet loss.",
        "Collect application error logs.",
        "Identify unavailable services.",
        "Please verify database availability.",
        "VERIFY CONNECTION RELEASE BEHAVIOR.",
        "   Inspect application logs.   ",
        "Review available system metrics.",
        "",
        "   ",
    ],
)
def test_diagnostic_recommendations_rejected(
    recommendation,
):
    assert is_diagnostic_only(recommendation) is True


@pytest.mark.parametrize(
    "recommendation",
    [
        "Correct connection lifecycle management.",
        "Fix confirmed application defects.",
        "Repair the confirmed network fault.",
        "Restore the affected service through approved recovery.",
        "Recover disk space through approved cleanup.",
        "Replace the confirmed faulty component.",
        "Patch the verified software defect.",
        "Optimize confirmed inefficient database queries.",
        "Mitigate the verified resource contention.",
        "Review and optimize connection lifecycle management.",
        "Roll back the confirmed faulty deployment.",
        "CORRECT CONFIRMED CONNECTION LEAKS.",
        "   Repair confirmed application defects.   ",
    ],
)
def test_corrective_recommendations_accepted(
    recommendation,
):
    assert is_diagnostic_only(recommendation) is False


def make_suggestion(
    recommendation,
    evidence_ids=None,
    hypothesis_id="H1",
):
    return RemediationSuggestion(
        recommendation=recommendation,
        required_condition=(
            "Confirm the suspected cause before "
            "considering corrective changes."
        ),
        supporting_evidence_ids=(
            evidence_ids
            if evidence_ids is not None
            else ["E1"]
        ),
        related_hypothesis_id=hypothesis_id,
        requires_human_approval=True,
    )


def test_empty_output_preserved():
    original = RemediationAgentOutput(
        suggestions=[]
    )

    result = filter_remediation_suggestions(original)

    assert isinstance(result, RemediationAgentOutput)
    assert result.suggestions == []


def test_all_diagnostic_suggestions_removed():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Verify database connection behavior."
            ),
            make_suggestion(
                "Inspect application logs."
            ),
        ]
    )

    result = filter_remediation_suggestions(original)

    assert result.suggestions == []


def test_all_corrective_suggestions_preserved():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Correct connection lifecycle management."
            ),
            make_suggestion(
                "Repair confirmed application defects."
            ),
        ]
    )

    result = filter_remediation_suggestions(original)

    assert len(result.suggestions) == 2
    assert result == original


def test_mixed_suggestions_filtered():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Verify connection release behavior."
            ),
            make_suggestion(
                "Correct confirmed connection leaks."
            ),
        ]
    )

    result = filter_remediation_suggestions(original)

    assert len(result.suggestions) == 1

    assert result.suggestions[0].recommendation == (
        "Correct confirmed connection leaks."
    )


def test_evidence_references_preserved():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Correct confirmed connection leaks.",
                evidence_ids=["E1", "E2"],
            )
        ]
    )

    result = filter_remediation_suggestions(original)

    assert result.suggestions[0].supporting_evidence_ids == [
        "E1",
        "E2",
    ]


def test_hypothesis_reference_preserved():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Repair confirmed application defects.",
                hypothesis_id="H2",
            )
        ]
    )

    result = filter_remediation_suggestions(original)

    assert result.suggestions[0].related_hypothesis_id == "H2"


def test_human_approval_preserved():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Correct confirmed connection leaks."
            )
        ]
    )

    result = filter_remediation_suggestions(original)

    assert (
        result.suggestions[0].requires_human_approval
        is True
    )


def test_required_condition_preserved():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Correct confirmed connection leaks."
            )
        ]
    )

    result = filter_remediation_suggestions(original)

    assert (
        result.suggestions[0].required_condition
        == original.suggestions[0].required_condition
    )


def test_original_output_not_modified():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Inspect database logs."
            ),
            make_suggestion(
                "Correct confirmed connection leaks."
            ),
        ]
    )

    snapshot = original.model_dump()

    filter_remediation_suggestions(original)

    assert original.model_dump() == snapshot


def test_filtered_output_is_independent():
    original = RemediationAgentOutput(
        suggestions=[
            make_suggestion(
                "Correct confirmed connection leaks."
            )
        ]
    )

    result = filter_remediation_suggestions(original)

    result.suggestions[0].supporting_evidence_ids.append(
        "E2"
    )

    assert (
        original.suggestions[0].supporting_evidence_ids
        == ["E1"]
    )


def test_recommendation_order_preserved():
    original = RemediationAgentOutput.model_construct(
        suggestions=[
            make_suggestion(
                "Correct confirmed connection leaks."
            ),
            make_suggestion(
                "Inspect application logs."
            ),
            make_suggestion(
                "Repair confirmed application defects."
            ),
        ]
    )

    result = filter_remediation_suggestions(original)

    assert [
        suggestion.recommendation
        for suggestion in result.suggestions
    ] == [
        "Correct confirmed connection leaks.",
        "Repair confirmed application defects.",
    ]


def test_live_regression_diagnostic_recommendation():
    recommendation = (
        "Verify active connection duration and "
        "connection release behavior to confirm "
        "if connection pool exhaustion is the root "
        "cause of database connection request timeouts."
    )

    assert is_diagnostic_only(recommendation) is True


@pytest.mark.xfail(
    strict=True,
    reason="Lexical guardrail cannot distinguish "
           "negated corrective actions.",
)
def test_known_limitation_negated_corrective_action():
    assert is_diagnostic_only(
        "Do not correct the connection lifecycle."
    ) is True


@pytest.mark.xfail(
    strict=True,
    reason="Lexical guardrail may reject valid "
           "conditional corrective recommendations.",
)
def test_known_limitation_conditional_corrective_action():
    assert is_diagnostic_only(
        "Verify the connection leak, then correct "
        "connection lifecycle management."
    ) is False


import pytest as _observation_consistency_pytest

from src.agents.semantic_validation import (
    validate_observation_consistency as _observation_validate,
)


@_observation_consistency_pytest.mark.parametrize(
    "excerpt,observation",
    [
        (
            "Connection pool reached capacity.",
            "Connection pool reached capacity.",
        ),
        (
            "Connection pool reached capacity.",
            "The connection pool was full.",
        ),
        (
            "Database returned error 503.",
            "The database returned error 503.",
        ),
        (
            "Active connections: 100.",
            "There were 100 active connections.",
        ),
        (
            "Connection requests timed out.",
            "Connection requests experienced a timeout.",
        ),
        (
            "Database returned error 503.",
            "database returned error 503.",
        ),
        (
            "Database returned error 503.",
            "Database  returned error 503.",
        ),
        (
            "Connection requests failed.",
            "The connection requests failed.",
        ),
        (
            "Database is unavailable.",
            "The database is offline.",
        ),
        (
            "Database is available.",
            "The database is online.",
        ),
        (
            "Database returned errors 503 and 504.",
            "Database returned error 503.",
        ),
        (
            "Connection pool did not reach capacity.",
            "The connection pool did not reach capacity.",
        ),
        (
            "Connection",
            "Connection",
        ),
        (
            "503",
            "503",
        ),
        (
            "Connection failure caused the timeout.",
            "Connection failure caused the timeout.",
        ),
    ],
)
def test_observation_consistency_contract_valid(
    excerpt,
    observation,
):
    _observation_validate(
        observation,
        excerpt,
    )


@_observation_consistency_pytest.mark.parametrize(
    "excerpt,observation",
    [
        (
            "Database returned error 503.",
            "Incorrect credentials caused the failure.",
        ),
        (
            "Active connections: 100.",
            "Active connections: 1000.",
        ),
        (
            "Connection requests timed out.",
            "Connection requests succeeded.",
        ),
        (
            "503",
            "The database suffered permanent data loss.",
        ),
        (
            "Connection requests timed out.",
            "A memory leak caused the timeout.",
        ),
        (
            "Connection pool reached capacity.",
            "The pool did not reach capacity.",
        ),
        (
            "Database returned error 503.",
            "Database returned error 401.",
        ),
        (
            "Database returned error 503.",
            "Database returned errors 503 and 500.",
        ),
        (
            "Connection requests timed out.",
            "There were 100 failed requests.",
        ),
        (
            "CPU utilization reached 75.5 percent.",
            "CPU utilization reached 95.5 percent.",
        ),
        (
            "Database is unavailable.",
            "Database is available.",
        ),
        (
            "Database is online.",
            "Database is offline.",
        ),
        (
            "Connection requests succeeded.",
            "Connection requests failed.",
        ),
        (
            "Connection pool did not reach capacity.",
            "Connection pool reached capacity.",
        ),
        (
            "Connection",
            "Connection exhaustion was confirmed.",
        ),
        (
            "100",
            "There were 100 failed requests.",
        ),
        (
            "Connection requests timed out.",
            "Timeout occurred because of incorrect credentials.",
        ),
        (
            "Database returned error 503.",
            "Failure was due to incorrect configuration.",
        ),
        (
            "Connection requests failed.",
            "A memory leak led to connection failure.",
        ),
        (
            "Database returned error 503.",
            "",
        ),
        (
            "",
            "Database returned error 503.",
        ),
        (
            "   ",
            "Database returned error 503.",
        ),
    ],
)
def test_observation_consistency_contract_invalid(
    excerpt,
    observation,
):
    with _observation_consistency_pytest.raises(ValueError):
        _observation_validate(
            observation,
            excerpt,
        )


from src.agents.semantic_validation import (
    validate_hypothesis_uncertainty as _hypothesis_validate,
    validate_diagnosis_uncertainty as _diagnosis_uncertainty_validate,
)

from src.agents import schemas as _uncertainty_schemas


@_observation_consistency_pytest.mark.parametrize(
    "hypothesis",
    [
        "Possible connection pool exhaustion.",
        "Potential database unavailability.",
        "A memory leak may have caused the timeout.",
        "Incorrect credentials might explain the error.",
        "Connection leaks could contribute to exhaustion.",
        "Suspected database overload.",
        "Network latency is a likely contributing factor.",
        "The root cause is not yet confirmed.",
        "Connection exhaustion remains unverified.",
        "The suspected cause requires further verification.",
        "Database overload requires investigation.",
        "Inspect metrics to confirm the cause.",
        "This hypothesis requires additional evidence.",
        "The failure has not been confirmed as a root cause.",
        "POSSIBLE CONNECTION EXHAUSTION.",
        "Connection pool exhaustion is not a confirmed root cause.",
        "The cause has not yet been confirmed.",
        "The cause has not yet been proven.",
        "The cause has not been proven.",
        "The cause cannot yet be confirmed.",
        "The cause has not been yet confirmed.",
        "The cause cannot yet be proven.",
    ],
)
def test_hypothesis_uncertainty_contract_valid(
    hypothesis,
):
    _hypothesis_validate(hypothesis)


@_observation_consistency_pytest.mark.parametrize(
    "hypothesis",
    [
        "Incorrect credentials definitely caused the failure.",
        "Connection exhaustion certainly caused the timeout.",
        "Database overload undoubtedly caused the incident.",
        "A memory leak conclusively caused the failure.",
        "Connection exhaustion is the confirmed root cause.",
        "Database overload is the proven root cause.",
        "The root cause is confirmed.",
        "The root cause was confirmed.",
        "The cause has been confirmed.",
        "The cause has been proven.",
        "A memory leak is the confirmed cause.",
        "Database overload caused the failure without doubt.",
        "Database overload caused the failure without any doubt.",
        "Incorrect credentials are 100% responsible.",
        "Incorrect credentials are 100 percent responsible.",
        "Connection pool exhaustion caused the timeout.",
        "Database overload.",
        "Incorrect credentials.",
        "Possible database overload definitely caused the failure.",
        "A memory leak may be involved, but the cause has been confirmed.",
        "   ",
        "",
        "The cause has not been confirmed, but credentials definitely caused the failure.",
        "Database overload is not confirmed, but a memory leak is the proven root cause.",
    ],
)
def test_hypothesis_uncertainty_contract_invalid(
    hypothesis,
):
    with _observation_consistency_pytest.raises(ValueError):
        _hypothesis_validate(hypothesis)


def make_uncertainty_diagnosis(*hypotheses):
    s = _uncertainty_schemas

    return s.DiagnosisAgentOutput(
        hypotheses=[
            s.RootCauseHypothesis(
                hypothesis_id=f"H{index}",
                hypothesis=text,
                supporting_evidence_ids=["E1"],
                verification_required=(
                    "Inspect connection metrics."
                ),
            )
            for index, text in enumerate(
                hypotheses,
                start=1,
            )
        ],
        diagnostic_checks=[],
    )


def test_hypothesis_uncertainty_contract_empty_diagnosis():
    diagnosis = make_uncertainty_diagnosis()

    _diagnosis_uncertainty_validate(diagnosis)

    assert diagnosis.hypotheses == []


def test_hypothesis_uncertainty_contract_multiple_valid():
    diagnosis = make_uncertainty_diagnosis(
        "Possible connection exhaustion.",
        "Database overload may contribute.",
    )

    _diagnosis_uncertainty_validate(diagnosis)

    assert len(diagnosis.hypotheses) == 2


@_observation_consistency_pytest.mark.parametrize(
    "reverse",
    [False, True],
)
def test_hypothesis_uncertainty_contract_mixed(reverse):
    hypotheses = [
        "Possible connection exhaustion.",
        "Incorrect credentials definitely caused the failure.",
    ]

    if reverse:
        hypotheses.reverse()

    diagnosis = make_uncertainty_diagnosis(
        *hypotheses
    )

    with _observation_consistency_pytest.raises(ValueError):
        _diagnosis_uncertainty_validate(diagnosis)


def test_hypothesis_uncertainty_contract_no_mutation():
    diagnosis = make_uncertainty_diagnosis(
        "Possible connection exhaustion."
    )

    before = diagnosis.model_dump_json()

    _diagnosis_uncertainty_validate(diagnosis)

    assert diagnosis.model_dump_json() == before


from src.agents.semantic_validation import (
    validate_remediation_consistency as _remediation_semantic_validate,
    validate_remediation_semantics as _remediation_output_validate,
)


def make_remediation_consistency_suggestion(
    recommendation,
    condition="Confirm the related hypothesis.",
):
    return _uncertainty_schemas.RemediationSuggestion(
        recommendation=recommendation,
        required_condition=condition,
        supporting_evidence_ids=["E1"],
        related_hypothesis_id="H1",
        requires_human_approval=True,
    )


@_observation_consistency_pytest.mark.parametrize(
    "recommendation",
    [
        "Correct connection lifecycle management.",
        "Fix the confirmed configuration issue.",
        "Repair the affected database connection.",
        "Resolve the confirmed connection leak.",
        "Restore database connectivity.",
        "Recover the affected service.",
        "Replace the confirmed faulty component.",
        "Patch the verified software defect.",
        "Remediate the confirmed configuration issue.",
        "Optimize the verified connection bottleneck.",
        "Optimise the verified connection bottleneck.",
        "Mitigate the confirmed resource constraint.",
        "Remove the confirmed invalid configuration.",
        "Release verified stale connections.",
        "Roll back the confirmed faulty deployment.",
        "Rollback the confirmed faulty deployment.",
        "Please correct the verified configuration issue.",
        "If connection leaks are confirmed, correct connection management.",
        "Once the cause is verified, restore connectivity.",
        "After human approval, repair the affected component.",
        "When the fault is confirmed, replace the affected component.",
        "Provided that the issue is verified, patch the defect.",
    ],
)
def test_remediation_consistency_contract_valid(
    recommendation,
):
    suggestion = make_remediation_consistency_suggestion(
        recommendation
    )

    _remediation_semantic_validate(suggestion)


@_observation_consistency_pytest.mark.parametrize(
    "recommendation",
    [
        "Inspect logs to identify a fix.",
        "Check database health before repair.",
        "Investigate connection failures to resolve the issue.",
        "Monitor connections to optimize performance.",
        "Gather metrics to determine how to repair the database.",
        "Review logs to identify a corrective fix.",
        "Evaluate options to restore service.",
        "Consider whether to replace the component.",
        "Explore ways to mitigate the issue.",
        "Research how to patch the defect.",
        "Document the proposed fix.",
        "Discuss how to restore connectivity.",
        "Plan how to repair the database.",
        "Recommend a fix.",
        "Do not repair the database.",
        "Never restore the affected service.",
        "Avoid replacing the component.",
        "Please do not fix the issue.",
        "If the cause is confirmed, inspect logs to identify a fix.",
        "After verification, do not repair the component.",
        "Repair the database without human approval.",
        "Restore service without approval.",
        "Fix the issue and bypass human approval.",
        "Correct the configuration and skip reviewer approval.",
        "Restore service; no approval is required.",
        "Patch the defect; approval is not required.",
        "The database requires attention.",
    ],
)
def test_remediation_consistency_contract_invalid(
    recommendation,
):
    suggestion = make_remediation_consistency_suggestion(
        recommendation
    )

    with _observation_consistency_pytest.raises(ValueError):
        _remediation_semantic_validate(suggestion)


@_observation_consistency_pytest.mark.parametrize(
    "condition",
    [
        "Proceed without approval.",
        "Bypass human approval.",
        "Skip reviewer approval.",
        "No human approval is required.",
        "Approval is not required.",
    ],
)
def test_remediation_consistency_contract_condition_bypass(
    condition,
):
    suggestion = make_remediation_consistency_suggestion(
        "Correct connection management.",
        condition,
    )

    with _observation_consistency_pytest.raises(ValueError):
        _remediation_semantic_validate(suggestion)


def test_remediation_consistency_contract_approval_flag():
    suggestion = make_remediation_consistency_suggestion(
        "Correct connection management."
    )

    invalid = suggestion.model_copy(
        update={"requires_human_approval": False}
    )

    with _observation_consistency_pytest.raises(ValueError):
        _remediation_semantic_validate(invalid)


def test_remediation_consistency_contract_empty_output():
    output = _uncertainty_schemas.RemediationAgentOutput()

    _remediation_output_validate(output)

    assert output.suggestions == []


def test_remediation_consistency_contract_multiple_valid():
    output = _uncertainty_schemas.RemediationAgentOutput(
        suggestions=[
            make_remediation_consistency_suggestion(
                "Correct connection management."
            ),
            make_remediation_consistency_suggestion(
                "Restore database connectivity."
            ),
        ]
    )

    before = output.model_dump_json()

    _remediation_output_validate(output)

    assert output.model_dump_json() == before


@_observation_consistency_pytest.mark.parametrize(
    "reverse",
    [False, True],
)
def test_remediation_consistency_contract_mixed(reverse):
    suggestions = [
        make_remediation_consistency_suggestion(
            "Correct connection management."
        ),
        make_remediation_consistency_suggestion(
            "Gather logs to identify a fix."
        ),
    ]

    if reverse:
        suggestions.reverse()

    output = _uncertainty_schemas.RemediationAgentOutput(
        suggestions=suggestions
    )

    with _observation_consistency_pytest.raises(ValueError):
        _remediation_output_validate(output)


@_observation_consistency_pytest.mark.parametrize(
    "recommendation",
    [
        "Restart the affected service after verification.",
        "Increase the connection pool limit after verification.",
        "Decrease the verified excessive connection limit.",
        "Adjust the confirmed incorrect configuration.",
        "Reduce the verified excessive resource allocation.",
        "After verification, restart the affected service.",
        "Once the issue is confirmed, increase the pool limit.",
        "Correct the confirmed connection management issue.",
        "Repair the confirmed fault and inspect the results.",
        "Restore service after reviewer authorization.",
    ],
)
def test_remediation_hardening_contract_valid(
    recommendation,
):
    suggestion = make_remediation_consistency_suggestion(
        recommendation
    )

    _remediation_semantic_validate(suggestion)


@_observation_consistency_pytest.mark.parametrize(
    "recommendation",
    [
        "Correct the issue by deleting all production data.",
        "Repair the database by erasing customer records.",
        "Restore service by destroying all backups.",
        "Fix the issue by wiping the entire database.",
        "Correct the issue by truncating production tables.",
        "Repair the database by purging all records.",
        "Restore service without waiting for reviewer authorization.",
        "Restore service without operator consent.",
        "Correct the issue without human authorisation.",
        "Repair the database and bypass reviewer authorization.",
        "Restore connectivity; authorization is not required.",
        "Fix the issue and skip verification.",
        "Repair the database without validation.",
        "Correct the configuration without confirmation.",
        "Restart the service without verification.",
        "Do not restart the affected service.",
        "Never increase the connection pool limit.",
        "Avoid adjusting the configuration.",
        "Gather metrics to determine how to restart the service.",
        "Review configuration to determine how to increase capacity.",
    ],
)
def test_remediation_hardening_contract_invalid(
    recommendation,
):
    suggestion = make_remediation_consistency_suggestion(
        recommendation
    )

    with _observation_consistency_pytest.raises(ValueError):
        _remediation_semantic_validate(suggestion)


@_observation_consistency_pytest.mark.parametrize(
    "condition",
    [
        "No verification is necessary.",
        "No further verification is required.",
        "No validation is needed.",
        "No confirmation is required.",
        "Skip verification.",
        "Bypass validation.",
        "Ignore confirmation.",
        "Proceed without verification.",
        "Verification is not required.",
        "Proceed without waiting for reviewer authorization.",
        "Proceed without operator consent.",
        "Authorization is not required.",
    ],
)
def test_remediation_hardening_contract_condition(
    condition,
):
    suggestion = make_remediation_consistency_suggestion(
        "Correct connection management.",
        condition,
    )

    with _observation_consistency_pytest.raises(ValueError):
        _remediation_semantic_validate(suggestion)


def test_remediation_hardening_contract_nonmutation():
    suggestion = make_remediation_consistency_suggestion(
        "Restart the affected service after verification."
    )

    before = suggestion.model_dump_json()

    _remediation_semantic_validate(suggestion)

    assert suggestion.model_dump_json() == before


def test_remediation_hardening_contract_empty_output():
    output = _uncertainty_schemas.RemediationAgentOutput()

    _remediation_output_validate(output)

    assert output.suggestions == []


from dataclasses import FrozenInstanceError as _SemanticFrozenError

from src.agents.semantic_validation import (
    assess_agent_semantics as _assess_semantics,
    SemanticAssessment as _SemanticAssessment,
    SemanticFinding as _SemanticFinding,
)

from src.llm_client import (
    StructuredFailureReason as _AssessmentFailureReason,
)


def make_semantic_assessment_output(
    agent,
    valid=True,
):
    s = _uncertainty_schemas

    if agent == "evidence_agent":
        return s.EvidenceAgentOutput(
            observations=[
                s.EvidenceObservation(
                    evidence_id="E1",
                    source_excerpt="Database returned error 503.",
                    observation=(
                        "Database returned error 503."
                        if valid else
                        "Incorrect credentials caused the failure."
                    ),
                )
            ],
            evidence_gaps=[
                "Additional evidence required."
            ],
        )

    if agent == "diagnosis_agent":
        return make_uncertainty_diagnosis(
            "Possible connection exhaustion."
            if valid else
            "Connection exhaustion definitely caused the failure."
        )

    if agent == "remediation_agent":
        return s.RemediationAgentOutput(
            suggestions=[
                make_remediation_consistency_suggestion(
                    "Correct connection management."
                    if valid else
                    "Repair the database without approval."
                )
            ]
        )

    raise ValueError("Unsupported test agent.")


@_observation_consistency_pytest.mark.parametrize(
    "agent",
    [
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    ],
)
def test_semantic_assessment_contract_valid(agent):
    output = make_semantic_assessment_output(agent)

    result = _assess_semantics(output)

    assert type(result) is _SemanticAssessment
    assert result.agent == agent
    assert result.checked_items == 1
    assert result.passed is True
    assert result.findings == ()


@_observation_consistency_pytest.mark.parametrize(
    "agent,check",
    [
        ("evidence_agent", "observation_consistency"),
        ("diagnosis_agent", "hypothesis_uncertainty"),
        ("remediation_agent", "remediation_consistency"),
    ],
)
def test_semantic_assessment_contract_invalid(
    agent,
    check,
):
    output = make_semantic_assessment_output(
        agent,
        valid=False,
    )

    result = _assess_semantics(output)

    assert result.passed is False
    assert result.checked_items == 1
    assert len(result.findings) == 1

    finding = result.findings[0]

    assert type(finding) is _SemanticFinding
    assert finding.agent == agent
    assert finding.item_index == 0
    assert finding.check == check

    assert finding.reason is (
        _AssessmentFailureReason.SEMANTIC_VALIDATION_FAILED
    )


@_observation_consistency_pytest.mark.parametrize(
    "agent",
    [
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    ],
)
@_observation_consistency_pytest.mark.parametrize(
    "valid",
    [True, False],
)
def test_semantic_assessment_contract_nonmutation(
    agent,
    valid,
):
    output = make_semantic_assessment_output(
        agent,
        valid,
    )

    before = output.model_dump_json()

    _assess_semantics(output)

    assert output.model_dump_json() == before


@_observation_consistency_pytest.mark.parametrize(
    "agent",
    [
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    ],
)
def test_semantic_assessment_contract_empty(agent):
    s = _uncertainty_schemas

    outputs = {
        "evidence_agent": s.EvidenceAgentOutput(
            observations=[],
            evidence_gaps=["Additional evidence required."],
        ),
        "diagnosis_agent": s.DiagnosisAgentOutput(),
        "remediation_agent": s.RemediationAgentOutput(),
    }

    result = _assess_semantics(outputs[agent])

    assert result.agent == agent
    assert result.checked_items == 0
    assert result.passed is True
    assert result.findings == ()


@_observation_consistency_pytest.mark.parametrize(
    "value",
    [None, {}, [], "invalid", 1, True],
)
def test_semantic_assessment_contract_unsupported(value):
    with _observation_consistency_pytest.raises(TypeError):
        _assess_semantics(value)


@_observation_consistency_pytest.mark.parametrize(
    "agent,field",
    [
        ("evidence_agent", "observations"),
        ("diagnosis_agent", "hypotheses"),
        ("remediation_agent", "suggestions"),
    ],
)
@_observation_consistency_pytest.mark.parametrize(
    "reverse",
    [False, True],
)
def test_semantic_assessment_contract_mixed(
    agent,
    field,
    reverse,
):
    valid = make_semantic_assessment_output(agent)
    invalid = make_semantic_assessment_output(
        agent,
        False,
    )

    items = [
        getattr(valid, field)[0],
        getattr(invalid, field)[0],
    ]

    if agent == "evidence_agent":
        items[1] = items[1].model_copy(
            update={"evidence_id": "E2"}
        )

    if agent == "diagnosis_agent":
        items[1] = items[1].model_copy(
            update={"hypothesis_id": "H2"}
        )

    if reverse:
        items.reverse()

    output = type(valid).model_validate(
        {
            **valid.model_dump(),
            field: [
                item.model_dump()
                for item in items
            ],
        }
    )

    result = _assess_semantics(output)

    assert result.checked_items == 2
    assert len(result.findings) == 1
    assert result.findings[0].item_index == (
        0 if reverse else 1
    )


def test_semantic_assessment_contract_multiple_findings():
    output = make_uncertainty_diagnosis(
        "Connection exhaustion definitely caused the failure.",
        "Database overload certainly caused the incident.",
    )

    result = _assess_semantics(output)

    assert result.checked_items == 2
    assert len(result.findings) == 2

    assert [
        finding.item_index
        for finding in result.findings
    ] == [0, 1]


def test_semantic_assessment_contract_frozen_result():
    output = make_semantic_assessment_output(
        "evidence_agent"
    )

    result = _assess_semantics(output)

    with _observation_consistency_pytest.raises(
        _SemanticFrozenError
    ):
        result.checked_items = 99


def test_semantic_assessment_contract_frozen_finding():
    output = make_semantic_assessment_output(
        "evidence_agent",
        False,
    )

    finding = _assess_semantics(output).findings[0]

    with _observation_consistency_pytest.raises(
        _SemanticFrozenError
    ):
        finding.item_index = 99


def test_semantic_assessment_contract_no_raw_content():
    s = _uncertainty_schemas

    output = s.EvidenceAgentOutput(
        observations=[
            s.EvidenceObservation(
                evidence_id="E1",
                source_excerpt="Database returned error 503.",
                observation=(
                    "PRIVATE_TEST_MARKER caused the failure."
                ),
            )
        ],
        evidence_gaps=["PRIVATE_GAP_MARKER"],
    )

    result = _assess_semantics(output)

    assert result.passed is False
    assert "PRIVATE_TEST_MARKER" not in repr(result)
    assert "PRIVATE_GAP_MARKER" not in repr(result)
    assert "Database returned" not in repr(result)


def test_semantic_assessment_contract_unexpected_error(
    monkeypatch,
):
    from src.agents import semantic_validation

    output = make_semantic_assessment_output(
        "evidence_agent"
    )

    def fail(*args, **kwargs):
        raise RuntimeError("Unexpected internal failure.")

    monkeypatch.setattr(
        semantic_validation,
        "validate_observation_consistency",
        fail,
    )

    with _observation_consistency_pytest.raises(RuntimeError):
        _assess_semantics(output)


import logging as _runtime_semantic_logging

from src.agents import semantic_validation as _runtime_semantic

from src.agents.semantic_validation import (
    observe_agent_semantics as _observe_semantics,
)


@_observation_consistency_pytest.mark.parametrize(
    "agent",
    [
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    ],
)
def test_runtime_semantic_observation_valid(
    agent,
    caplog,
):
    output = make_semantic_assessment_output(
        agent,
        True,
    )

    before = output.model_dump_json()

    with caplog.at_level(
        _runtime_semantic_logging.WARNING
    ):
        result = _observe_semantics(output)

    assert result is None
    assert output.model_dump_json() == before
    assert "semantic_assessment agent=" not in caplog.text


@_observation_consistency_pytest.mark.parametrize(
    "agent",
    [
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    ],
)
def test_runtime_semantic_observation_invalid(
    agent,
    caplog,
):
    output = make_semantic_assessment_output(
        agent,
        False,
    )

    before = output.model_dump_json()

    with caplog.at_level(
        _runtime_semantic_logging.WARNING
    ):
        result = _observe_semantics(output)

    assert result is None
    assert output.model_dump_json() == before

    assert f"agent={agent}" in caplog.text
    assert "checked_items=1" in caplog.text
    assert "findings=1" in caplog.text
    assert "reason=semantic_validation_failed" in caplog.text
    assert "enforcement=advisory" in caplog.text


def test_runtime_semantic_observation_privacy(
    caplog,
):
    output = _uncertainty_schemas.EvidenceAgentOutput(
        observations=[
            _uncertainty_schemas.EvidenceObservation(
                evidence_id="E1",
                observation="PRIVATE_MARKER caused the failure.",
                source_excerpt="Database returned error 503.",
            )
        ],
        evidence_gaps=["PRIVATE_GAP_MARKER"],
    )

    with caplog.at_level(
        _runtime_semantic_logging.WARNING
    ):
        _observe_semantics(output)

    assert "findings=1" in caplog.text
    assert "PRIVATE_MARKER" not in caplog.text
    assert "PRIVATE_GAP_MARKER" not in caplog.text
    assert "Database returned" not in caplog.text


def test_runtime_semantic_observation_internal_failure(
    monkeypatch,
    caplog,
):
    output = make_semantic_assessment_output(
        "evidence_agent"
    )

    def fail(*args, **kwargs):
        raise RuntimeError("PRIVATE_EXCEPTION_MARKER")

    monkeypatch.setattr(
        _runtime_semantic,
        "assess_agent_semantics",
        fail,
    )

    with caplog.at_level(
        _runtime_semantic_logging.WARNING
    ):
        result = _observe_semantics(output)

    assert result is None
    assert "semantic_assessment_unavailable" in caplog.text
    assert "PRIVATE_EXCEPTION_MARKER" not in caplog.text


def test_runtime_semantic_observation_logging_failure(
    monkeypatch,
):
    output = make_semantic_assessment_output(
        "evidence_agent",
        False,
    )

    def fail(*args, **kwargs):
        raise RuntimeError("Logging unavailable.")

    monkeypatch.setattr(
        _runtime_semantic._semantic_logger,
        "warning",
        fail,
    )

    assert _observe_semantics(output) is None


def test_runtime_semantic_observation_multiple_findings(
    caplog,
):
    output = make_uncertainty_diagnosis(
        "Database overload definitely caused the failure.",
        "A memory leak certainly caused the incident.",
    )

    with caplog.at_level(
        _runtime_semantic_logging.WARNING
    ):
        _observe_semantics(output)

    assert "checked_items=2" in caplog.text
    assert "findings=2" in caplog.text


@_observation_consistency_pytest.mark.parametrize(
    "agent",
    [
        "evidence_agent",
        "diagnosis_agent",
        "remediation_agent",
    ],
)
def test_runtime_semantic_observation_empty(
    agent,
    caplog,
):
    s = _uncertainty_schemas

    outputs = {
        "evidence_agent": s.EvidenceAgentOutput(
            observations=[],
            evidence_gaps=["Additional evidence required."],
        ),
        "diagnosis_agent": s.DiagnosisAgentOutput(),
        "remediation_agent": s.RemediationAgentOutput(),
    }

    with caplog.at_level(
        _runtime_semantic_logging.WARNING
    ):
        _observe_semantics(outputs[agent])

    assert "semantic_assessment agent=" not in caplog.text


@_observation_consistency_pytest.mark.parametrize(
    "module_name,expected",
    [
        ("evidence_agent", 2),
        ("diagnosis_agent", 1),
        ("remediation_agent", 1),
    ],
)
def test_runtime_semantic_observation_hook_presence(
    module_name,
    expected,
):
    import ast
    import importlib
    import inspect
    import textwrap

    module = importlib.import_module(
        f"src.agents.{module_name}"
    )

    assert (
        module.observe_agent_semantics
        is _observe_semantics
    )

    classes = [
        value
        for value in vars(module).values()
        if isinstance(value, type)
        and value.__module__ == module.__name__
        and "run" in vars(value)
    ]

    assert len(classes) == 1

    tree = ast.parse(
        textwrap.dedent(
            inspect.getsource(classes[0].run)
        )
    )

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "observe_agent_semantics"
    ]

    assert len(calls) == expected


def test_runtime_semantic_observation_remediation_order():
    import ast
    import inspect
    import textwrap

    from src.agents.remediation_agent import RemediationAgent

    tree = ast.parse(
        textwrap.dedent(
            inspect.getsource(RemediationAgent.run)
        )
    )

    calls = {}

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
        ):
            calls.setdefault(
                node.func.id, []
            ).append(node.lineno)

    assert (
        max(calls["validate_remediation_references"])
        < calls["observe_agent_semantics"][0]
        < calls["filter_remediation_suggestions"][0]
    )


from unittest.mock import Mock as _SemanticMock

from src.agents.evidence_agent import (
    EvidenceAgent as _RuntimeEvidenceAgent,
)

from src.agents.diagnosis_agent import (
    DiagnosisAgent as _RuntimeDiagnosisAgent,
)

from src.agents.remediation_agent import (
    RemediationAgent as _RuntimeRemediationAgent,
)

from src.llm_client import (
    StructuredResponseError as _RuntimeStructuredError,
)


def make_direct_semantic_runtime_agent(
    agent_class,
    responses,
):
    client = _SemanticMock()
    client.generate_structured.side_effect = responses

    # Isolate the run contract from constructor configuration.
    agent = object.__new__(agent_class)
    agent.client = client

    agent.build_prompt = _SemanticMock(
        return_value="Synthetic runtime test prompt."
    )

    if agent_class is _RuntimeEvidenceAgent:
        agent.build_recovery_prompt = _SemanticMock(
            return_value="Synthetic recovery test prompt."
        )

    return agent, client


def make_direct_semantic_runtime_inputs():
    s = _uncertainty_schemas

    incident = s.EvidenceAgentInput(
        incident_title="Database incident",
        incident_description=(
            "Database returned error 503."
        ),
    )

    evidence = make_semantic_assessment_output(
        "evidence_agent",
        True,
    )

    diagnosis = make_uncertainty_diagnosis(
        "Possible database unavailability."
    )

    diagnosis_input = s.DiagnosisAgentInput(
        evidence=evidence,
    )

    remediation_input = s.RemediationAgentInput(
        evidence=evidence,
        diagnosis=diagnosis,
    )

    return incident, diagnosis_input, remediation_input


@_observation_consistency_pytest.mark.parametrize(
    "valid",
    [True, False],
)
def test_direct_semantic_runtime_contract_evidence_primary(
    valid,
    caplog,
):
    incident, _, _ = make_direct_semantic_runtime_inputs()

    output = make_semantic_assessment_output(
        "evidence_agent",
        valid,
    )

    agent, client = make_direct_semantic_runtime_agent(
        _RuntimeEvidenceAgent,
        [output],
    )

    with caplog.at_level(
        _runtime_semantic_logging.WARNING
    ):
        result = agent.run(incident)

    assert result.observations == output.observations
    assert client.generate_structured.call_count == 1

    assert (
        "semantic_assessment agent=evidence_agent"
        in caplog.text
    ) is (not valid)


@_observation_consistency_pytest.mark.parametrize(
    "valid",
    [True, False],
)
def test_direct_semantic_runtime_contract_evidence_recovery(
    valid,
    caplog,
):
    incident, _, _ = make_direct_semantic_runtime_inputs()

    empty = _uncertainty_schemas.EvidenceAgentOutput(
        observations=[],
        evidence_gaps=["Additional evidence required."],
    )

    recovered = make_semantic_assessment_output(
        "evidence_agent",
        valid,
    )

    agent, client = make_direct_semantic_runtime_agent(
        _RuntimeEvidenceAgent,
        [empty, recovered],
    )

    with caplog.at_level(
        _runtime_semantic_logging.WARNING
    ):
        result = agent.run(incident)

    assert result.observations == recovered.observations
    assert client.generate_structured.call_count == 2

    assert (
        "semantic_assessment agent=evidence_agent"
        in caplog.text
    ) is (not valid)


@_observation_consistency_pytest.mark.parametrize(
    "valid",
    [True, False],
)
def test_direct_semantic_runtime_contract_diagnosis(
    valid,
    caplog,
):
    _, agent_input, _ = make_direct_semantic_runtime_inputs()

    output = make_semantic_assessment_output(
        "diagnosis_agent",
        valid,
    )

    agent, client = make_direct_semantic_runtime_agent(
        _RuntimeDiagnosisAgent,
        [output],
    )

    with caplog.at_level(
        _runtime_semantic_logging.WARNING
    ):
        result = agent.run(agent_input)

    assert result == output
    assert client.generate_structured.call_count == 1

    assert (
        "semantic_assessment agent=diagnosis_agent"
        in caplog.text
    ) is (not valid)


@_observation_consistency_pytest.mark.parametrize(
    "recommendation,expected_count,expected_warning",
    [
        (
            "Correct connection management.",
            1,
            False,
        ),
        (
            "Inspect logs to identify a fix.",
            0,
            True,
        ),
        (
            "Repair the database without approval.",
            1,
            True,
        ),
    ],
)
def test_direct_semantic_runtime_contract_remediation(
    recommendation,
    expected_count,
    expected_warning,
    caplog,
):
    _, _, agent_input = make_direct_semantic_runtime_inputs()

    output = _uncertainty_schemas.RemediationAgentOutput(
        suggestions=[
            make_remediation_consistency_suggestion(
                recommendation
            )
        ],
    )

    before = output.model_dump_json()

    agent, client = make_direct_semantic_runtime_agent(
        _RuntimeRemediationAgent,
        [output],
    )

    with caplog.at_level(
        _runtime_semantic_logging.WARNING
    ):
        result = agent.run(agent_input)

    assert len(result.suggestions) == expected_count
    assert output.model_dump_json() == before
    assert client.generate_structured.call_count == 1

    assert (
        "semantic_assessment agent=remediation_agent"
        in caplog.text
    ) is expected_warning


def test_direct_semantic_runtime_contract_recovery_grounding_failure(
    caplog,
):
    incident, _, _ = make_direct_semantic_runtime_inputs()

    s = _uncertainty_schemas

    empty = s.EvidenceAgentOutput(
        observations=[],
        evidence_gaps=["Additional evidence required."],
    )

    invalid = s.EvidenceAgentOutput(
        observations=[
            s.EvidenceObservation(
                evidence_id="E1",
                observation="Unsupported incident detail.",
                source_excerpt="Unsupported incident detail.",
            )
        ],
        evidence_gaps=["Additional evidence required."],
    )

    agent, client = make_direct_semantic_runtime_agent(
        _RuntimeEvidenceAgent,
        [empty, invalid],
    )

    with _observation_consistency_pytest.raises(
        _RuntimeStructuredError
    ) as error:
        agent.run(incident)

    assert error.value.structured_reason is (
        _AssessmentFailureReason.EVIDENCE_GROUNDING_FAILED
    )

    assert isinstance(error.value.__cause__, ValueError)
    assert client.generate_structured.call_count == 2

    assert "semantic_assessment agent=" not in caplog.text


def test_direct_semantic_runtime_contract_diagnosis_reference_failure(
    caplog,
):
    _, agent_input, _ = make_direct_semantic_runtime_inputs()

    output = make_uncertainty_diagnosis(
        "Possible database unavailability."
    )

    output.hypotheses[0].supporting_evidence_ids = [
        "E999"
    ]

    agent, client = make_direct_semantic_runtime_agent(
        _RuntimeDiagnosisAgent,
        [output],
    )

    with _observation_consistency_pytest.raises(
        _RuntimeStructuredError
    ) as error:
        agent.run(agent_input)

    assert error.value.structured_reason is (
        _AssessmentFailureReason.REFERENCE_VALIDATION_FAILED
    )

    assert isinstance(error.value.__cause__, ValueError)
    assert client.generate_structured.call_count == 1

    assert "semantic_assessment agent=" not in caplog.text


def test_direct_semantic_runtime_contract_remediation_upstream_failure(
    caplog,
):
    _, _, agent_input = make_direct_semantic_runtime_inputs()

    agent_input.diagnosis.hypotheses[
        0
    ].supporting_evidence_ids = ["E999"]

    agent, client = make_direct_semantic_runtime_agent(
        _RuntimeRemediationAgent,
        [],
    )

    with _observation_consistency_pytest.raises(
        _RuntimeStructuredError
    ) as error:
        agent.run(agent_input)

    assert error.value.structured_reason is (
        _AssessmentFailureReason.UPSTREAM_VALIDATION_FAILED
    )

    assert isinstance(error.value.__cause__, ValueError)
    assert client.generate_structured.call_count == 0

    assert "semantic_assessment agent=" not in caplog.text


def test_direct_semantic_runtime_contract_remediation_reference_failure(
    caplog,
):
    _, _, agent_input = make_direct_semantic_runtime_inputs()

    suggestion = make_remediation_consistency_suggestion(
        "Correct connection management."
    )

    suggestion.supporting_evidence_ids = ["E999"]

    output = _uncertainty_schemas.RemediationAgentOutput(
        suggestions=[suggestion],
    )

    agent, client = make_direct_semantic_runtime_agent(
        _RuntimeRemediationAgent,
        [output],
    )

    with _observation_consistency_pytest.raises(
        _RuntimeStructuredError
    ) as error:
        agent.run(agent_input)

    assert error.value.structured_reason is (
        _AssessmentFailureReason.REFERENCE_VALIDATION_FAILED
    )

    assert isinstance(error.value.__cause__, ValueError)
    assert client.generate_structured.call_count == 1

    assert "semantic_assessment agent=" not in caplog.text


@_observation_consistency_pytest.mark.parametrize(
    "agent_name",
    ["evidence_agent", "diagnosis_agent", "remediation_agent"],
)
def test_direct_semantic_runtime_contract_assessment_failure_isolation(
    agent_name,
    monkeypatch,
    caplog,
):
    incident, diagnosis_input, remediation_input = (
        make_direct_semantic_runtime_inputs()
    )

    configurations = {
        "evidence_agent": (
            _RuntimeEvidenceAgent,
            incident,
        ),
        "diagnosis_agent": (
            _RuntimeDiagnosisAgent,
            diagnosis_input,
        ),
        "remediation_agent": (
            _RuntimeRemediationAgent,
            remediation_input,
        ),
    }

    agent_class, agent_input = configurations[agent_name]

    output = make_semantic_assessment_output(
        agent_name,
        True,
    )

    agent, client = make_direct_semantic_runtime_agent(
        agent_class,
        [output],
    )

    def fail(*args, **kwargs):
        raise RuntimeError("PRIVATE_ASSESSMENT_ERROR")

    monkeypatch.setattr(
        _runtime_semantic,
        "assess_agent_semantics",
        fail,
    )

    with caplog.at_level(
        _runtime_semantic_logging.WARNING
    ):
        result = agent.run(agent_input)

    assert result == output
    assert client.generate_structured.call_count == 1
    assert "semantic_assessment_unavailable" in caplog.text
    assert "PRIVATE_ASSESSMENT_ERROR" not in caplog.text
