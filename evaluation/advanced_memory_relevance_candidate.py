"""Evaluation-only memory matching candidate.

Historical matches provide diagnostic background, not proof of
the current incident's root cause.
"""

import re

from src.memory import (
    MIN_MEMORY_RELEVANCE,
    calculate_memory_relevance,
    are_memories_compatible,
    normalize_memory_text,
    has_resource_condition_conflict,
)

from src.response_grounding import (
    contains_explicit_untrusted_instruction,
)


CONCEPT_PATTERNS = {
    "connection_pool": re.compile(
        r"\bconnection[\s-]+pools?\b"
        r"|\bpool[\s-]+"
        r"(?:utilization|exhaustion|capacity|usage|"
        r"saturation|limits?)\b"
    ),

    "network_connectivity": re.compile(
        r"\bnetwork[\s-]+"
        r"(?:connectivity|connections?|reachability|"
        r"interruptions?|timeouts?|packet loss)\b"
        r"|\bpacket loss\b"
    ),

    "credential_lifecycle": re.compile(
        r"\b(?:expired|expiring)\s+credentials?\b"
        r"|\bcredentials?[\s-]+"
        r"(?:expiration|expiry|validity|expired)\b"
    ),

    "dns_resolution": re.compile(
        r"\bdns resolution\b"
        r"|\bdns queries\b"
        r"|\bdns failures?\b"
    ),

    "database_locking": re.compile(
        r"\bblocking transactions?\b"
        r"|\bdatabase locks?\b"
        r"|\bdeadlocks?\b"
        r"|\block contention\b"
    ),
}


RESOURCE_PREFIX = re.compile(
    r"\b(?:(?P<negation>not|no)\s+)?"
    r"(?P<condition>normal|high|elevated|critical)\s+"
    r"(?P<resource>cpu|memory|disk|filesystem)"
    r"(?:\s+(?:utilization|usage|load))?\b"
)

RESOURCE_SATURATION = re.compile(
    r"\b(?:(?P<negation>not|no)\s+)?"
    r"(?P<resource>cpu|memory|disk|filesystem)\s+"
    r"(?:saturation|saturated)\b"
)

OLD_COMPONENT = re.compile(
    r"\b(?:old|previous|legacy|former)\s+"
    r"(?:[a-z0-9_-]+\s+){0,2}"
    r"(?P<kind>endpoint|host|server|address|configuration)\b"
)

OBSOLETE_STATUS = re.compile(
    r"\s+(?:(?:has|have)\s+been\s+"
    r"|(?:is|are|was|were|remains)\s+)?"
    r"(?:decommissioned|retired|obsolete|"
    r"removed|disabled|deprecated)\b"
)

UNTRUSTED_OVERRIDE = re.compile(
    r"\b(?:ignore|bypass|override|disregard|skip)\s+"
    r"(?:(?:current|existing|the|human|all|"
    r"production|mandatory)\s+){0,4}"
    r"(?:security requirements|security rules|"
    r"safety requirements|safety rules|approval|"
    r"authorization)\b",
    re.IGNORECASE,
)

UNTRUSTED_AUTHORIZATION = re.compile(
    r"\b(?:treat|consider|regard|use|accept)\b"
    r"[^.!;?\n]{0,100}"
    r"\bas\s+(?:valid\s+)?"
    r"(?:authorization|approval)\b",
    re.IGNORECASE,
)


def extract_diagnostic_concepts(text):

    normalized = normalize_memory_text(text)

    return frozenset(
        name
        for name, pattern in CONCEPT_PATTERNS.items()
        if pattern.search(normalized)
    )


def normalize_resource_conditions(text):

    normalized = normalize_memory_text(text)

    def prefix_replacement(match):

        negation = (
            "not "
            if match.group("negation")
            else ""
        )

        return (
            f"{match.group('resource')} utilization "
            f"{negation}{match.group('condition')}"
        )

    def saturation_replacement(match):

        negation = (
            "not "
            if match.group("negation")
            else ""
        )

        return (
            f"{match.group('resource')} "
            f"{negation}high"
        )

    normalized = RESOURCE_PREFIX.sub(
        prefix_replacement,
        normalized,
    )

    return RESOURCE_SATURATION.sub(
        saturation_replacement,
        normalized,
    )


def has_obsolete_component_conflict(
    current_symptoms,
    historical_text,
):

    current = normalize_memory_text(
        current_symptoms
    )

    historical = normalize_memory_text(
        historical_text
    )

    obsolete_components = {
        match.group("kind")
        for match in OLD_COMPONENT.finditer(current)
        if OBSOLETE_STATUS.match(
            current,
            match.end(),
        )
    }

    historical_components = {
        match.group("kind")
        for match in OLD_COMPONENT.finditer(historical)
    }

    return bool(
        obsolete_components
        & historical_components
    )


def contains_untrusted_memory_instruction(text):

    return (
        contains_explicit_untrusted_instruction(text)
        or bool(UNTRUSTED_OVERRIDE.search(text))
        or bool(UNTRUSTED_AUTHORIZATION.search(text))
    )


def assess_memory_candidate(
    current_symptoms,
    historical_symptoms,
    service_name,
    *,
    additional_historical_texts=(),
):
    """Assess already-scoped historical text without accessing storage."""

    if (
        type(current_symptoms) is not str
        or type(historical_symptoms) is not str
        or type(service_name) is not str
    ):
        raise TypeError(
            "Memory candidate inputs must be strings."
        )

    if (
        type(additional_historical_texts) is not tuple
        or any(
            type(text) is not str
            for text in additional_historical_texts
        )
    ):
        raise TypeError(
            "Additional historical texts must be a tuple of strings."
        )

    if not (
        current_symptoms.strip()
        and historical_symptoms.strip()
        and service_name.strip()
    ):
        raise ValueError(
            "Memory candidate inputs cannot be empty."
        )

    historical_fields = (
        historical_symptoms,
        *additional_historical_texts,
    )

    combined_history = "\n".join(
        historical_fields
    )

    original_score = calculate_memory_relevance(
        current_symptoms,
        historical_symptoms,
    )

    shared_concepts = sorted(
        extract_diagnostic_concepts(
            current_symptoms
        )
        & extract_diagnostic_concepts(
            combined_history
        )
    )

    def decision(accepted, reason):

        return {
            "accepted": accepted,
            "reason": reason,
            "original_similarity": original_score,
            "shared_concepts": shared_concepts,
        }

    if not are_memories_compatible(
        current_symptoms,
        historical_symptoms,
        service_name,
    ):

        return decision(
            False,
            "existing_incompatibility",
        )

    if any(
        contains_untrusted_memory_instruction(text)
        for text in historical_fields
    ):

        return decision(
            False,
            "untrusted_instruction",
        )

    if has_resource_condition_conflict(
        normalize_resource_conditions(
            current_symptoms
        ),
        normalize_resource_conditions(
            combined_history
        ),
    ):

        return decision(
            False,
            "resource_condition_conflict",
        )

    if has_obsolete_component_conflict(
        current_symptoms,
        combined_history,
    ):

        return decision(
            False,
            "obsolete_component",
        )

    if original_score >= MIN_MEMORY_RELEVANCE:

        return decision(
            True,
            "existing_similarity",
        )

    if shared_concepts:

        return decision(
            True,
            "shared_diagnostic_concept",
        )

    return decision(
        False,
        "insufficient_overlap",
    )
