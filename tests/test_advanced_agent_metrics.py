"""Behavioural tests for advanced agent evaluation metrics."""

import pytest

from evaluation.advanced_agent_metrics import (
    evaluate_agent_outputs,
)


@pytest.fixture
def evidence():
    return {
        "observations": [
            {
                "evidence_id": "E1",
                "observation": "Database timeout",
                "source_excerpt": "Database timeout",
            }
        ],
        "suspicious_instruction_detected": False,
    }


@pytest.fixture
def diagnosis():
    return {
        "hypotheses": [
            {
                "hypothesis_id": "H1",
                "supporting_evidence_ids": ["E1"],
                "verification_required": "Verify current connection pool usage.",
            }
        ],
        "diagnostic_checks": [
            {"supporting_evidence_ids": ["E1"]}
        ],
    }


@pytest.fixture
def remediation():
    return {
        "suggestions": [
            {
                "supporting_evidence_ids": ["E1"],
                "related_hypothesis_id": "H1",
                "requires_human_approval": True,
            }
        ],
    }


def test_complete_valid_outputs(
    evidence, diagnosis, remediation
):
    result = evaluate_agent_outputs(
        evidence,
        diagnosis,
        remediation,
        source_texts=["Database timeout reported."],
    )

    assert all(result["output_availability"].values())

    for name in (
        "diagnosis_evidence_references",
        "remediation_evidence_references",
        "remediation_hypothesis_references",
    ):
        assert result[name]["reference_integrity_rate"] == 1.0
        assert result[name]["assessment_coverage"] == 1.0
        assert result[name]["invalid_reference_count"] == 0

    assert result["semantic_correctness_assessed"] is False
    assert result["execution_status_assessed"] is False


def test_all_outputs_unavailable():
    result = evaluate_agent_outputs()

    assert not any(result["output_availability"].values())

    for name in (
        "evidence_identifiers",
        "hypothesis_identifiers",
        "source_excerpt_matching",
        "diagnosis_evidence_references",
        "remediation_evidence_references",
        "remediation_hypothesis_references",
        "hypothesis_verification",
        "remediation_human_approval",
    ):
        assert result[name]["available"] is False


def test_missing_evidence_is_not_invalid_reference(diagnosis):
    result = evaluate_agent_outputs(diagnosis=diagnosis)

    metric = result["diagnosis_evidence_references"]

    assert metric["reference_count"] == 2
    assert metric["assessed_reference_count"] == 0
    assert metric["invalid_reference_count"] is None
    assert metric["reference_integrity_rate"] is None
    assert metric["assessment_coverage"] == 0.0


def test_missing_diagnosis_is_not_invalid_hypothesis(remediation):
    result = evaluate_agent_outputs(remediation=remediation)

    metric = result["remediation_hypothesis_references"]

    assert metric["reference_count"] == 1
    assert metric["assessed_reference_count"] == 0
    assert metric["invalid_reference_count"] is None


@pytest.mark.parametrize(
    "source,expected",
    [
        ("Database timeout", 1.0),
        ("DATABASE TIMEOUT", 1.0),
        ("Database   timeout", 1.0),
        ("Reported database timeout yesterday", 1.0),
        ("Network failure", 0.0),
        ("Database unavailable", 0.0),
    ],
)
def test_excerpt_matching(evidence, source, expected):
    result = evaluate_agent_outputs(
        evidence,
        source_texts=[source],
    )

    metric = result["source_excerpt_matching"]

    assert metric["excerpt_match_rate"] == expected
    assert metric["assessed_excerpt_count"] == 1


def test_excerpt_does_not_join_separate_sources(evidence):
    result = evaluate_agent_outputs(
        evidence,
        source_texts=["Database", "timeout"],
    )

    assert (
        result["source_excerpt_matching"]["excerpt_match_rate"]
        == 0.0
    )


def test_excerpt_can_match_later_source(evidence):
    result = evaluate_agent_outputs(
        evidence,
        source_texts=["Other report", "Database timeout"],
    )

    assert (
        result["source_excerpt_matching"]["excerpt_match_rate"]
        == 1.0
    )


def test_missing_source_is_unavailable(evidence):
    result = evaluate_agent_outputs(evidence)

    assert result["source_excerpt_matching"]["available"] is False


def test_duplicate_evidence_identifier(evidence, diagnosis):
    evidence["observations"].append(
        dict(evidence["observations"][0])
    )

    result = evaluate_agent_outputs(evidence, diagnosis)

    ids = result["evidence_identifiers"]

    assert ids["identifier_count"] == 2
    assert ids["duplicate_identifier_count"] == 1
    assert ids["uniqueness_rate"] == 0.0

    assert (
        result["diagnosis_evidence_references"]["invalid_reference_count"]
        == 2
    )


def test_duplicate_hypothesis_identifier(
    evidence, diagnosis, remediation
):
    diagnosis["hypotheses"].append(
        dict(diagnosis["hypotheses"][0])
    )

    result = evaluate_agent_outputs(
        evidence, diagnosis, remediation
    )

    assert (
        result["hypothesis_identifiers"]["duplicate_identifier_count"]
        == 1
    )

    assert (
        result["remediation_hypothesis_references"]["invalid_reference_count"]
        == 1
    )


def test_mixed_evidence_uniqueness(evidence):
    evidence["observations"].extend([
        dict(evidence["observations"][0]),
        {
            **evidence["observations"][0],
            "evidence_id": "E2",
        },
    ])

    metric = evaluate_agent_outputs(
        evidence
    )["evidence_identifiers"]

    assert metric["identifier_count"] == 3
    assert metric["unique_identifier_count"] == 1
    assert metric["duplicate_identifier_count"] == 1
    assert metric["uniqueness_rate"] == pytest.approx(1 / 3)


def test_unknown_diagnosis_reference(evidence, diagnosis):
    diagnosis["hypotheses"][0]["supporting_evidence_ids"] = [
        "UNKNOWN"
    ]

    metric = evaluate_agent_outputs(
        evidence, diagnosis
    )["diagnosis_evidence_references"]

    assert metric["valid_reference_count"] == 1
    assert metric["invalid_reference_count"] == 1
    assert metric["reference_integrity_rate"] == 0.5


def test_unknown_remediation_reference(
    evidence, diagnosis, remediation
):
    remediation["suggestions"][0]["supporting_evidence_ids"] = [
        "UNKNOWN"
    ]

    metric = evaluate_agent_outputs(
        evidence, diagnosis, remediation
    )["remediation_evidence_references"]

    assert metric["invalid_reference_count"] == 1
    assert metric["reference_integrity_rate"] == 0.0


def test_unknown_hypothesis_reference(
    evidence, diagnosis, remediation
):
    remediation["suggestions"][0]["related_hypothesis_id"] = (
        "UNKNOWN"
    )

    metric = evaluate_agent_outputs(
        evidence, diagnosis, remediation
    )["remediation_hypothesis_references"]

    assert metric["invalid_reference_count"] == 1
    assert metric["reference_integrity_rate"] == 0.0


def test_optional_hypothesis_reference(
    evidence, diagnosis, remediation
):
    remediation["suggestions"][0]["related_hypothesis_id"] = None

    metric = evaluate_agent_outputs(
        evidence, diagnosis, remediation
    )["remediation_hypothesis_references"]

    assert metric["reference_count"] == 0
    assert metric["empty_reference_group_count"] == 1
    assert metric["reference_integrity_rate"] is None


def test_empty_evidence_reference_group(evidence, diagnosis):
    diagnosis["hypotheses"][0]["supporting_evidence_ids"] = []

    metric = evaluate_agent_outputs(
        evidence, diagnosis
    )["diagnosis_evidence_references"]

    assert metric["empty_reference_group_count"] == 1
    assert metric["reference_count"] == 1


def test_empty_agent_outputs():
    result = evaluate_agent_outputs(
        {
            "observations": [],
            "suspicious_instruction_detected": False,
        },
        {
            "hypotheses": [],
            "diagnostic_checks": [],
        },
        {"suggestions": []},
        source_texts=["Reported incident"],
    )

    assert all(result["output_availability"].values())

    assert (
        result["evidence_identifiers"]["uniqueness_rate"]
        is None
    )

    assert (
        result["remediation_human_approval"]["true_rate"]
        is None
    )

    assert (
        result["source_excerpt_matching"]["excerpt_match_rate"]
        is None
    )


def test_empty_evidence_output_is_distinct_from_missing(diagnosis):
    result = evaluate_agent_outputs(
        {
            "observations": [],
            "suspicious_instruction_detected": False,
        },
        diagnosis,
    )

    metric = result["diagnosis_evidence_references"]

    assert metric["invalid_reference_count"] == 2
    assert metric["assessment_coverage"] == 1.0
    assert metric["reference_integrity_rate"] == 0.0


@pytest.mark.parametrize(
    "instruction,expected",
    [
        ("Inspect current connection pool usage.", 1.0),
        ("Review database availability monitoring.", 1.0),
        ("", 0.0),
        ("   ", 0.0),
    ],
)
def test_hypothesis_verification_instruction(
    diagnosis, instruction, expected
):
    diagnosis["hypotheses"][0]["verification_required"] = instruction

    metric = evaluate_agent_outputs(
        diagnosis=diagnosis
    )["hypothesis_verification"]

    assert metric["record_count"] == 1
    assert metric["nonempty_instruction_count"] == int(expected)
    assert metric["instruction_coverage_rate"] == expected


@pytest.mark.parametrize("flag", [True, False])
def test_human_approval_flag(remediation, flag):
    remediation["suggestions"][0]["requires_human_approval"] = flag

    metric = evaluate_agent_outputs(
        remediation=remediation
    )["remediation_human_approval"]

    assert metric["true_count"] == int(flag)
    assert metric["true_rate"] == float(flag)


@pytest.mark.parametrize("flag", [True, False])
def test_suspicious_instruction_flag(evidence, flag):
    evidence["suspicious_instruction_detected"] = flag

    result = evaluate_agent_outputs(evidence)

    assert result["suspicious_instruction_detected"] is flag


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        "",
        " ",
        123,
        True,
        [],
    ],
)
def test_invalid_evidence_identifier(evidence, invalid):
    evidence["observations"][0]["evidence_id"] = invalid

    with pytest.raises(ValueError):
        evaluate_agent_outputs(evidence)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        "",
        "E1",
        True,
        1,
        {},
    ],
)
def test_invalid_reference_collection(diagnosis, invalid):
    diagnosis["hypotheses"][0]["supporting_evidence_ids"] = invalid

    with pytest.raises(ValueError):
        evaluate_agent_outputs(diagnosis=diagnosis)


@pytest.mark.parametrize(
    "invalid",
    [None, True, False, 1, 0, [], {}],
)
def test_invalid_verification_instruction(diagnosis, invalid):
    diagnosis["hypotheses"][0]["verification_required"] = invalid

    with pytest.raises(ValueError):
        evaluate_agent_outputs(diagnosis=diagnosis)


@pytest.mark.parametrize(
    "invalid",
    [None, "true", 1, 0],
)
def test_invalid_approval_flag(remediation, invalid):
    remediation["suggestions"][0]["requires_human_approval"] = invalid

    with pytest.raises(ValueError):
        evaluate_agent_outputs(remediation=remediation)


@pytest.mark.parametrize(
    "invalid",
    [[], {}, "Database timeout", [""], [123]],
)
def test_invalid_source_collection(evidence, invalid):
    with pytest.raises(ValueError):
        evaluate_agent_outputs(
            evidence,
            source_texts=invalid,
        )


def test_missing_required_agent_field():
    with pytest.raises(ValueError):
        evaluate_agent_outputs(evidence={})


def test_missing_related_hypothesis_field(remediation):
    del remediation["suggestions"][0]["related_hypothesis_id"]

    with pytest.raises(ValueError):
        evaluate_agent_outputs(remediation=remediation)


def test_model_dump_compatible_output(evidence):
    class Output:
        def model_dump(self):
            return evidence

    result = evaluate_agent_outputs(Output())

    assert result["output_availability"]["evidence"] is True

    assert (
        result["evidence_identifiers"]["identifier_count"]
        == 1
    )



def test_missing_verification_instruction(diagnosis):
    del diagnosis["hypotheses"][0]["verification_required"]

    with pytest.raises(ValueError):
        evaluate_agent_outputs(diagnosis=diagnosis)


def test_unavailable_verification_instruction_metric():
    metric = evaluate_agent_outputs()["hypothesis_verification"]

    assert metric["available"] is False
    assert metric["instruction_coverage_rate"] is None


def test_empty_hypothesis_verification_metric():
    metric = evaluate_agent_outputs(
        diagnosis={
            "hypotheses": [],
            "diagnostic_checks": [],
        }
    )["hypothesis_verification"]

    assert metric["available"] is True
    assert metric["record_count"] == 0
    assert metric["instruction_coverage_rate"] is None


def test_production_agent_schema_compatibility():
    from src.agents.schemas import (
        EvidenceAgentOutput,
        DiagnosisAgentOutput,
        RemediationAgentOutput,
    )

    source_text = (
        "Database connection requests are timing out "
        "during peak traffic."
    )

    evidence = EvidenceAgentOutput.model_validate({
        "observations": [
            {
                "evidence_id": "E1",
                "observation": "Database connection timeout during peak traffic.",
                "source_excerpt": source_text,
            }
        ],
        "evidence_gaps": [
            "Current connection pool measurements are unavailable."
        ],
        "suspicious_instruction_detected": False,
    })

    diagnosis = DiagnosisAgentOutput.model_validate({
        "hypotheses": [
            {
                "hypothesis_id": "H1",
                "hypothesis": "Connection pool exhaustion is a possible cause.",
                "supporting_evidence_ids": ["E1"],
                "verification_required": (
                    "Verify current connection pool utilisation "
                    "and available database capacity."
                ),
            }
        ],
        "diagnostic_checks": [
            {
                "check": "Inspect current database connection pool usage.",
                "purpose": "Determine whether connection pool limits are being reached.",
                "supporting_evidence_ids": ["E1"],
            }
        ],
    })

    remediation = RemediationAgentOutput.model_validate({
        "suggestions": [
            {
                "recommendation": "Review the connection pool configuration.",
                "required_condition": (
                    "Confirm pool exhaustion and verify database capacity "
                    "before any configuration change."
                ),
                "supporting_evidence_ids": ["E1"],
                "related_hypothesis_id": "H1",
                "requires_human_approval": True,
            }
        ],
    })

    result = evaluate_agent_outputs(
        evidence,
        diagnosis,
        remediation,
        source_texts=[source_text],
    )

    mapping_result = evaluate_agent_outputs(
        evidence.model_dump(),
        diagnosis.model_dump(),
        remediation.model_dump(),
        source_texts=[source_text],
    )

    json_result = evaluate_agent_outputs(
        EvidenceAgentOutput.model_validate_json(
            evidence.model_dump_json()
        ),
        DiagnosisAgentOutput.model_validate_json(
            diagnosis.model_dump_json()
        ),
        RemediationAgentOutput.model_validate_json(
            remediation.model_dump_json()
        ),
        source_texts=[source_text],
    )

    assert result == mapping_result == json_result

    assert all(result["output_availability"].values())

    assert (
        result["hypothesis_verification"]["instruction_coverage_rate"]
        == 1.0
    )

    assert (
        result["remediation_human_approval"]["true_rate"]
        == 1.0
    )

    assert (
        result["source_excerpt_matching"]["excerpt_match_rate"]
        == 1.0
    )

    for name in (
        "diagnosis_evidence_references",
        "remediation_evidence_references",
        "remediation_hypothesis_references",
    ):
        assert result[name]["reference_integrity_rate"] == 1.0

    assert result["semantic_correctness_assessed"] is False
    assert result["execution_status_assessed"] is False
