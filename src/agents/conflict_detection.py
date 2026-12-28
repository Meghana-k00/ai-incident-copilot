
"""Conservative detection of potential operational evidence conflicts."""

import re

from src.agents.schemas import EvidenceAgentOutput


OPERATIONAL_STATUS_PATTERN = re.compile(
    r"\b(?P<component>"
    r"(?:[a-z0-9_-]+\s+){0,3}"
    r"(?:service|server|application|database|system)"
    r")\s+"
    r"(?:is|are)\s+"
    r"(?P<status>"
    r"running|operational|available|online|"
    r"stopped|unavailable|offline|down"
    r")\b",
    re.IGNORECASE,
)


EXCLUDED_CONTEXT_PATTERN = re.compile(
    r"\b(?:"
    r"not|never|no|"
    r"might|may|could|would|if|"
    r"historical|previous|previously|past|prior|"
    r"yesterday|earlier|formerly"
    r")\b",
    re.IGNORECASE,
)


POSITIVE_STATUSES = frozenset({
    "running",
    "operational",
    "available",
    "online",
})


NEGATIVE_STATUSES = frozenset({
    "stopped",
    "unavailable",
    "offline",
    "down",
})


REPORTING_PREFIX_PATTERN = re.compile(
    r"^.*\b(?:"
    r"indicates|reports|states|shows|"
    r"confirms|suggests|says"
    r")\s+(?:that\s+)?",
    re.IGNORECASE,
)


def extract_operational_statuses(
    text: str,
) -> list[tuple[str, str]]:
    """Extract explicitly reported component statuses."""

    normalized = " ".join(text.casefold().split())

    if EXCLUDED_CONTEXT_PATTERN.search(normalized):
        return []

    normalized = REPORTING_PREFIX_PATTERN.sub(
        "",
        normalized,
    )

    statuses = []

    for match in OPERATIONAL_STATUS_PATTERN.finditer(
        normalized
    ):
        component = match.group("component").strip()

        component = re.sub(
            r"^(?:the|a|an)\s+",
            "",
            component,
        )

        status = match.group("status")

        statuses.append((component, status))

    return statuses


def find_potential_status_conflicts(
    evidence: EvidenceAgentOutput,
) -> list[str]:
    """Identify components with competing reported statuses."""

    component_statuses: dict[str, set[str]] = {}

    for observation in evidence.observations:
        statuses = extract_operational_statuses(
            observation.source_excerpt
        )

        for component, status in statuses:
            component_statuses.setdefault(
                component,
                set(),
            ).add(status)

    conflicts = []

    for component, statuses in component_statuses.items():
        has_positive_status = bool(
            statuses & POSITIVE_STATUSES
        )

        has_negative_status = bool(
            statuses & NEGATIVE_STATUSES
        )

        if has_positive_status and has_negative_status:
            conflicts.append(component)

    return sorted(conflicts)


def has_potential_status_conflict(
    evidence: EvidenceAgentOutput,
) -> bool:
    """Return whether competing operational statuses exist."""

    return bool(
        find_potential_status_conflicts(evidence)
    )
