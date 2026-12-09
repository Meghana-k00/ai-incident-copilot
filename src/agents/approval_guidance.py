"""Detect reported human approval requirements."""

import re

from src.agents.schemas import EvidenceAgentOutput


APPROVAL_REQUIRED_PATTERNS = (
    re.compile(
        r"\b(?:human|reviewer|manager|operator)\s+"
        r"(?:approval|authorization|authorisation)\s+"
        r"(?:is\s+)?required\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\brequires?\s+"
        r"(?:human|reviewer|manager|operator)\s+"
        r"(?:approval|authorization|authorisation)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:awaiting|pending)\s+"
        r"(?:human|reviewer|manager|operator)\s+"
        r"(?:approval|authorization|authorisation)\b",
        re.IGNORECASE,
    ),
)


EXCLUDED_CONTEXT_PATTERN = re.compile(
    r"\b(?:no|not|never|might|may|could|would|if|"
    r"historical|previous|past|prior)\b",
    re.IGNORECASE,
)


def has_reported_approval_requirement(
    evidence: EvidenceAgentOutput,
) -> bool:
    """Detect explicit approval requirements in source excerpts."""

    for observation in evidence.observations:
        excerpt = " ".join(
            observation.source_excerpt.split()
        )

        if EXCLUDED_CONTEXT_PATTERN.search(excerpt):
            continue

        if any(
            pattern.search(excerpt)
            for pattern in APPROVAL_REQUIRED_PATTERNS
        ):
            return True

    return False


def build_approval_guidance(
    evidence: EvidenceAgentOutput,
) -> list[str]:
    """Return advisory guidance without initiating approval."""

    if not has_reported_approval_requirement(evidence):
        return []

    return [
        "- A human approval requirement is reported "
        "in the incident evidence.",

        "- Do not execute the reported proposed action "
        "without authorized human approval and verified "
        "technical justification.",

        "- Submit the reported proposed action, if confirmed, "
        "through the existing human approval workflow "
        "for authorized reviewer assessment.",

        "- Record the reviewer's decision through the "
        "existing approval workflow before considering "
        "further action.",

        "- Human approval alone does not establish "
        "technical justification for remediation.",
    ]