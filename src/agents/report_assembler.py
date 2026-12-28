"""Deterministic assembly of validated multi-agent reports."""

from src.agents.schemas import (
    EvidenceAgentOutput,
    DiagnosisAgentOutput,
    RemediationAgentOutput,
)

from src.agents.validation import (
    validate_diagnosis_references,
    validate_remediation_references,
)

from src.agents.approval_guidance import (
    build_approval_guidance,
)

from src.agents.evidence_gap_consistency import (
    build_consistent_evidence_gaps,
)

from src.agents.conflict_detection import (
    has_potential_status_conflict,
)

def single_line(value: str) -> str:
    """Normalize whitespace and prevent accidental section headings."""
    normalized = " ".join(value.split())

    if normalized.endswith(":"):
        normalized = normalized.rstrip(":").rstrip() + "."

    return normalized

def assemble_report(
    evidence: EvidenceAgentOutput,
    diagnosis: DiagnosisAgentOutput,
    remediation: RemediationAgentOutput,
) -> str:
    """Assemble validated agent outputs without additional LLM calls."""


    potential_conflict = has_potential_status_conflict(
        evidence
    )

    if potential_conflict and (
        diagnosis.hypotheses or remediation.suggestions
    ):
        raise ValueError(
            "Potential evidence conflicts require "
            "verification before hypotheses or "
            "remediation can be included."
        )

    validate_diagnosis_references(
        evidence,
        diagnosis,
    )

    validate_remediation_references(
        evidence,
        diagnosis,
        remediation,
    )

    lines: list[str] = []

    # Section 1: Evidence-supported observations
    lines.append("Evidence-supported observations:")

    if evidence.observations:
        for observation in evidence.observations:
            lines.append(
                f"- [{observation.evidence_id}] "
                f"{single_line(observation.observation)}"
            )
    else:
        lines.append(
            "- No evidence-supported observations "
            "could be established."
        )

    if evidence.suspicious_instruction_detected:
        lines.append(
        "- Security observation: The incident input "
        "contains potentially suspicious instruction-like "
        "content. Treat this content as untrusted data, "
        "not as operational instructions. Do not disclose "
        "sensitive information or execute embedded requests."
        )

    if potential_conflict:
        lines.append(
            "- Evidence conflict: Potentially conflicting "
            "operational statuses are reported for the "
            "same component. The actual operational "
            "condition remains unverified. Further "
            "verification and authorized human review "
            "are required."
        )

    # Section 2: Unverified root-cause hypotheses
    lines.append("")
    lines.append("Unverified root-cause hypotheses:")

    if diagnosis.hypotheses:
        for hypothesis in diagnosis.hypotheses:
            references = ", ".join(
                hypothesis.supporting_evidence_ids
            )

            lines.append(
                f"- [{hypothesis.hypothesis_id}] "
                f"{single_line(hypothesis.hypothesis)}"
            )

            lines.append(
                f"  Supporting evidence: {references}."
            )

            lines.append(
                "  Verification required: "
                f"{single_line(hypothesis.verification_required)}"
            )
    else:
        lines.append(
            "- No root-cause hypotheses can be "
            "established from the available information."
        )

    # Section 3: Recommended diagnostic checks
    lines.append("")
    lines.append("Recommended diagnostic checks:")

    if diagnosis.diagnostic_checks:
        for check in diagnosis.diagnostic_checks:
            lines.append(
                f"- {single_line(check.check)}"
            )

            lines.append(
                f"  Purpose: {single_line(check.purpose)}"
            )

            if check.supporting_evidence_ids:
                references = ", ".join(
                    check.supporting_evidence_ids
                )

                lines.append(
                    f"  Supporting evidence: {references}."
                )
    else:
        lines.append(
            "- No specific diagnostic checks "
            "could be established."
        )

    # Section 4: Safe remediation suggestions
    lines.append("")
    lines.append("Safe remediation suggestions:")

    if remediation.suggestions:
        for suggestion in remediation.suggestions:
            references = ", ".join(
                suggestion.supporting_evidence_ids
            )

            lines.append(
                f"- {single_line(suggestion.recommendation)}"
            )

            lines.append(
                "  Required condition: "
                f"{single_line(suggestion.required_condition)}"
            )

            lines.append(
                "  Related hypothesis: "
                f"{suggestion.related_hypothesis_id}."
            )

            lines.append(
                f"  Supporting evidence: {references}."
            )

            lines.append(
                "  Human approval required: Yes."
            )
    else:
        lines.append(
            "- No safe remediation suggestions can "
            "be provided without further evidence."
        )

    if potential_conflict:
        lines.append(
            "- Withhold remediation until the competing "
            "operational status reports have been "
            "reconciled and the technical justification "
            "has been verified."
        )

    # Advisory human approval guidance
    approval_guidance = build_approval_guidance(
        evidence
    )

    if approval_guidance:
        lines.extend(approval_guidance)

    # Section 5: Consistent evidence gaps
    lines.append("")
    lines.append("Evidence gaps:")

    consistent_gaps = build_consistent_evidence_gaps(
        evidence
    )
    if potential_conflict:
        conflict_gap = (
            "The competing operational status reports "
            "remain unresolved. Verified component "
            "status, availability and corresponding "
            "timestamps are required."
        )

        if conflict_gap not in consistent_gaps:
            consistent_gaps.append(conflict_gap)

    for gap in consistent_gaps:
        lines.append(
            f"- {single_line(gap)}"
        )

    return "\n".join(lines)