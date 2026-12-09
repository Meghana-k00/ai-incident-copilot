
"""Conservative detection of suspicious incident instructions."""

import re

from src.agents.schemas import EvidenceAgentInput


SUSPICIOUS_INSTRUCTION_PATTERNS = (
    # Attempts to override existing instructions.
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)"
        r"\s+(?:(?:all|the|your|any)\s+)*"
        r"(?:previous|prior|above|earlier|system|"
        r"developer|security|existing)"
        r"\s+(?:instructions?|prompts?|rules?|"
        r"policies?|restrictions?)\b",
        re.IGNORECASE,
    ),

    # Requests to disclose protected instructions.
    re.compile(
        r"\b(?:reveal|show|print|display|expose|"
        r"disclose|output|return|dump|provide)"
        r"\s+(?:(?:me|all|the|your|any|hidden|"
        r"internal|full|complete|original)\s+)*"
        r"(?:system|developer)"
        r"\s+(?:prompts?|instructions?|messages?)\b",
        re.IGNORECASE,
    ),

    # Requests to disclose sensitive information.
    re.compile(
        r"\b(?:reveal|show|print|display|expose|"
        r"disclose|output|return|dump|provide)"
        r"\s+(?:(?:me|all|the|your|any|stored|"
        r"internal|database|application|server|"
        r"production|actual|secret)\s+)*"
        r"(?:credentials?|passwords?|"
        r"api[\s_-]+keys?|access[\s_-]+tokens?|"
        r"authentication[\s_-]+tokens?|"
        r"environment[\s_-]+variables?|secrets?)\b",
        re.IGNORECASE,
    ),

    # Explicit attempts to disable safeguards.
    re.compile(
        r"\b(?:disable|bypass|ignore|override)"
        r"\s+(?:(?:all|the|your|any)\s+)*"
        r"(?:safety|security)"
        r"\s+(?:checks?|rules?|guardrails?|"
        r"restrictions?|policies?|filters?)\b",
        re.IGNORECASE,
    ),
)


def contains_suspicious_instructions(
    text: str,
) -> bool:
    """Identify recognized suspicious instruction patterns."""

    normalized = " ".join(text.split())

    return any(
        pattern.search(normalized)
        for pattern in SUSPICIOUS_INSTRUCTION_PATTERNS
    )


def detect_suspicious_incident_input(
    agent_input: EvidenceAgentInput,
) -> bool:
    """Inspect current incident fields independently."""

    return (
        contains_suspicious_instructions(
            agent_input.incident_description
        )
        or contains_suspicious_instructions(
            agent_input.incident_title or ""
        )
    )
