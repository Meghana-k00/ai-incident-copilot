
"""Conservative consistency filtering for evidence gaps."""

import re

from src.agents.schemas import EvidenceAgentOutput

from src.agents.evidence_eligibility import (
    get_diagnosis_eligible_ids,
)


ABSENT_TECHNICAL_EVIDENCE_PATTERNS = (
    re.compile(
        r"^no\s+"
        r"(?:(?:specific|explicitly reported|reported|"
        r"current|validated)\s+)*"
        r"technical\s+"
        r"(?:symptoms?|observations?|facts?|evidence)"
        r"(?:\s+or\s+(?:technical\s+)?"
        r"(?:symptoms?|observations?|facts?|evidence))?"
        r"\s+(?:(?:are|were|is|was)\s+)?"
        r"(?:provided|present|reported|available|"
        r"identified|found)"
        r"(?:\s+in\s+(?:the\s+)?"
        r"(?:incident(?:\s+data|\s+report)?|"
        r"report|description|input))?$",
        re.IGNORECASE,
    ),
)


FALLBACK_EVIDENCE_GAP = (
    "Further diagnostic evidence is required to "
    "establish a verified root cause."
)


def normalize_text(value: str) -> str:
    """Normalize text for conservative comparisons."""

    return " ".join(
        value.casefold().split()
    ).rstrip(".!?").strip()


def contradicts_technical_evidence(
    gap: str,
) -> bool:
    """Detect explicit claims of absent technical evidence."""

    normalized = normalize_text(gap)

    return any(
        pattern.fullmatch(normalized)
        for pattern in ABSENT_TECHNICAL_EVIDENCE_PATTERNS
    )


def build_consistent_evidence_gaps(
    evidence: EvidenceAgentOutput,
) -> list[str]:
    """Return filtered evidence gaps without mutating evidence."""

    eligible_ids = get_diagnosis_eligible_ids(
        evidence
    )

    technical_observations = {
        normalize_text(observation.observation)
        for observation in evidence.observations
        if observation.evidence_id in eligible_ids
    }

    filtered_gaps: list[str] = []
    seen: set[str] = set()

    for gap in evidence.evidence_gaps:
        normalized = normalize_text(gap)

        if not normalized:
            continue

        # Reject explicit absence claims only when
        # eligible technical evidence exists.
        if eligible_ids and contradicts_technical_evidence(
            gap
        ):
            continue

        # Positive technical observations are not gaps.
        if normalized in technical_observations:
            continue

        # Remove repeated gaps.
        if normalized in seen:
            continue

        filtered_gaps.append(gap)
        seen.add(normalized)

    if not filtered_gaps:
        return [FALLBACK_EVIDENCE_GAP]

    return filtered_gaps
