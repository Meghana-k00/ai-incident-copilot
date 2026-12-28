"""Cross-agent evidence and reference validation."""

from src.agents.schemas import (
    EvidenceAgentInput,
    EvidenceAgentOutput,
    DiagnosisAgentOutput,
    RemediationAgentOutput,
)

from src.agents.evidence_eligibility import (
    get_diagnosis_eligible_ids,
)

def validate_evidence_grounding(
    agent_input: EvidenceAgentInput,
    evidence: EvidenceAgentOutput,
) -> None:
    """Verify that evidence excerpts exist in the current incident."""

    source_text = "\n".join(
        value
        for value in (
            agent_input.incident_title,
            agent_input.incident_description,
        )
        if value
    )

    normalized_source = " ".join(
        source_text.casefold().split()
    )

    for observation in evidence.observations:
        normalized_excerpt = " ".join(
            observation.source_excerpt.casefold().split()
        )

        if normalized_excerpt not in normalized_source:
            raise ValueError(
                f"Evidence {observation.evidence_id} "
                "contains an unsupported source excerpt."
            )


def validate_diagnosis_references(
    evidence: EvidenceAgentOutput,
    diagnosis: DiagnosisAgentOutput,
) -> None:
    """Reject hypotheses and checks referencing unknown evidence."""

    from src.agents import schemas as _boundary_schemas

    _revalidate_reference_boundary(
        evidence,
        _boundary_schemas.EvidenceAgentOutput,
    )
    _revalidate_reference_boundary(
        diagnosis,
        _boundary_schemas.DiagnosisAgentOutput,
    )

    valid_evidence_ids = {
        item.evidence_id
        for item in evidence.observations
    }
    eligible_evidence_ids = get_diagnosis_eligible_ids(
        evidence
    )

    for hypothesis in diagnosis.hypotheses:
        supporting_ids = set(
            hypothesis.supporting_evidence_ids
        )

        unknown_ids = (
            supporting_ids - valid_evidence_ids
        )

        if unknown_ids:
            raise ValueError(
                f"Hypothesis {hypothesis.hypothesis_id} "
                f"references unknown evidence: "
                f"{sorted(unknown_ids)}"
            )

        ineligible_ids = (
            supporting_ids - eligible_evidence_ids
        )

        if ineligible_ids:
            raise ValueError(
                f"Hypothesis {hypothesis.hypothesis_id} "
                f"references ineligible technical evidence: "
                f"{sorted(ineligible_ids)}"
            )
    for check in diagnosis.diagnostic_checks:
        unknown_ids = (
            set(check.supporting_evidence_ids)
            - valid_evidence_ids
        )

        if unknown_ids:
            raise ValueError(
                "Diagnostic check references unknown evidence: "
                f"{sorted(unknown_ids)}"
            )


def validate_remediation_references(
    evidence: EvidenceAgentOutput,
    diagnosis: DiagnosisAgentOutput,
    remediation: RemediationAgentOutput,
) -> None:
    """Verify remediation references and supporting evidence."""

    from src.agents import schemas as _boundary_schemas

    _revalidate_reference_boundary(
        evidence,
        _boundary_schemas.EvidenceAgentOutput,
    )
    _revalidate_reference_boundary(
        diagnosis,
        _boundary_schemas.DiagnosisAgentOutput,
    )
    _revalidate_reference_boundary(
        remediation,
        _boundary_schemas.RemediationAgentOutput,
    )

    validate_diagnosis_references(evidence, diagnosis)

    valid_evidence_ids = {
        item.evidence_id
        for item in evidence.observations
    }
    eligible_evidence_ids = get_diagnosis_eligible_ids(
        evidence
    )
    hypotheses = {
        item.hypothesis_id: item
        for item in diagnosis.hypotheses
    }

    for suggestion in remediation.suggestions:
        hypothesis_id = suggestion.related_hypothesis_id

        if hypothesis_id not in hypotheses:
            raise ValueError(
                "Remediation references unknown hypothesis: "
                f"{hypothesis_id}"
            )

        supporting_ids = set(
            suggestion.supporting_evidence_ids
        )

        unknown_ids = (
            supporting_ids - valid_evidence_ids
        )

        if unknown_ids:
            raise ValueError(
                "Remediation references unknown evidence: "
                f"{sorted(unknown_ids)}"
            )

        ineligible_ids = (
            supporting_ids - eligible_evidence_ids
        )

        if ineligible_ids:
            raise ValueError(
                "Remediation references ineligible "
                "technical evidence: "
                f"{sorted(ineligible_ids)}"
            )

        hypothesis_evidence = set(
            hypotheses[
                hypothesis_id
            ].supporting_evidence_ids
        )

        if not supporting_ids.intersection(
            hypothesis_evidence
        ):
            raise ValueError(
                "Remediation must reference evidence "
                "supporting its related hypothesis."
            )


def _revalidate_reference_boundary(value, schema):
    """Recheck schema invariants at a reference validation boundary."""

    if not isinstance(value, schema):
        raise ValueError(
            "Unexpected reference boundary object."
        )

    # Rebuild from field data instead of validating the
    # existing instance, which Pydantic may trust.
    schema.model_validate(
        value.model_dump(
            mode="python",
            warnings=False,
        )
    )
