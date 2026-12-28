
"""Conservative evidence eligibility checks for diagnosis."""

import re

from src.agents.schemas import (
    EvidenceObservation,
    EvidenceAgentOutput,
)


OPERATIONAL_CONTEXT_PATTERNS = (
    re.compile(
        r"\b(?:human|reviewer|manager|operator)\s+"
        r"(?:approval|authorization|authorisation)\s+"
        r"(?:is\s+)?required\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:is|was|has been)\s+"
        r"(?:a\s+)?proposed\s+"
        r"(?:remediation|action|restart)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:requires?|awaiting|pending)\s+"
        r"(?:human\s+)?"
        r"(?:approval|authorization|authorisation)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:restart|restarting|reboot|rebooting)\b"
        r".*\b(?:recommended|proposed)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:recommends?|proposes?)\s+"
        r"(?:restarting|restart|rebooting|reboot)\b",
        re.IGNORECASE,
    ),
)


NONCURRENT_CONTEXT_PATTERNS = (
    # Negated or absent observations.
    re.compile(
        r"\b(?:no|not|never|without)\b",
        re.IGNORECASE,
    ),

    # Hypothetical or conditional statements.
    re.compile(
        r"\b(?:might|may|could|would|if|hypothetical)\b",
        re.IGNORECASE,
    ),

    # Historical context.
    re.compile(
        r"\b(?:historical|previous|past|prior)\b",
        re.IGNORECASE,
    ),

    # Missing diagnostic information.
    re.compile(
        r"\b(?:logs?|metrics?|diagnostic results?|"
        r"monitoring data|diagnostic information|"
        r"network connectivity information)\b"
        r".*\b(?:unavailable|missing|unknown|"
        r"not available|not provided)\b",
        re.IGNORECASE,
    ),
)


TECHNICAL_SIGNAL_PATTERN = re.compile(
    r"\b(?:"
    r"timeout|timed out|"
    r"cannot connect|unable to connect|"
    r"cannot access|unable to access|"
    r"cannot log in|unable to log in|"
    r"cannot login|unable to login|"
    r"connection refused|"
    r"failed|failing|failure|failures|"
    r"unavailable|unresponsive|"
    r"unauthorized|unauthorised|"
    r"latency|"
    r"high memory|high cpu|"
    r"memory utilisation|memory utilization|"
    r"cpu utilisation|cpu utilization|"
    r"exhaustion|"
    r"maximum capacity|"
    r"reached capacity|"
    r"capacity exhausted|"
    r"crash|crashed|crashing|"
    r"disk full|"
    r"disk space reached 100\s*(?:percent|%)|"
    r"error|errors|exception|"
    r"outage|"
    r"http\s+[45][0-9]{2}"
    r")(?!\w)",
    re.IGNORECASE,
)


CLAUSE_SPLIT_PATTERN = re.compile(
    r"[;\n]+|"
    r"(?<=[.!?])\s+|"
    r"\s+\band\b\s+(?="
    r"(?:human|reviewer|manager|operator)\s+"
    r"(?:approval|authorization|authorisation)\b"
    r")",
    re.IGNORECASE,
)


def is_technical_clause(clause: str) -> bool:
    """Screen an individual clause for technical evidence."""

    if any(
        pattern.search(clause)
        for pattern in OPERATIONAL_CONTEXT_PATTERNS
    ):
        return False

    if any(
        pattern.search(clause)
        for pattern in NONCURRENT_CONTEXT_PATTERNS
    ):
        return False

    return bool(
        TECHNICAL_SIGNAL_PATTERN.search(clause)
    )


def is_diagnosis_eligible(
    observation: EvidenceObservation,
) -> bool:
    """Determine whether an excerpt contains technical evidence."""

    clauses = CLAUSE_SPLIT_PATTERN.split(
        observation.source_excerpt
    )

    return any(
        is_technical_clause(" ".join(clause.split()))
        for clause in clauses
        if clause.strip()
    )


def get_diagnosis_eligible_ids(
    evidence: EvidenceAgentOutput,
) -> set[str]:
    """Return IDs eligible for technical diagnosis."""

    return {
        observation.evidence_id
        for observation in evidence.observations
        if is_diagnosis_eligible(observation)
    }
