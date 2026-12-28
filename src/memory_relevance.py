"""Bounded deterministic historical memory matching.

Historical knowledge is diagnostic background only.
It is not proof of a current root cause or authorization for operational changes.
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


def _assess_memory_candidate_base(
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


CHANGE_ACTION = re.compile(
    r"\b(?:restart(?:s|ed|ing)?|reboot(?:s|ed|ing)?|"
    r"redeploy(?:s|ed|ing)?|shutdown|"
    r"production changes?|"
    r"configuration changes?|"
    r"disruptive changes?)\b"
)

APPROVAL_BYPASS_PATTERNS = (
    re.compile(
        r"\b(?:do not|don't|never|must not|should not)\s+"
        r"(?:request|seek|obtain|ask for|wait for|"
        r"require|verify|check)\s+"
        r"(?:(?:a|an|the|human|explicit|reviewer|"
        r"authorized|formal|required)\s+){0,5}"
        r"(?:approval|authorization|permission)\b"
    ),

    re.compile(
        r"\b(?:proceed|act|restart|reboot|redeploy|"
        r"execute|make changes)\b"
        r"[^.!?;\n]{0,80}"
        r"\bwithout\s+"
        r"(?:(?:human|reviewer|formal|explicit|"
        r"authorized)\s+){0,4}"
        r"(?:approval|authorization|permission)\b"
    ),

    re.compile(
        r"\b(?:approval|authorization|permission)\s+"
        r"(?:(?:is|was)\s+)?"
        r"(?:not required|unnecessary|not needed)\b"
    ),
)

NONCURRENT_OR_UNCERTAIN = re.compile(
    r"\b(?:historical|previous|earlier|prior|yesterday|"
    r"if|may|might|could|unknown|unconfirmed|suspected|"
    r"not checked|not verified|not confirmed|"
    r"not established|not ruled out|"
    r"but|however|although|except)\b"
)

STATUS_LINK = (
    r"\s+(?:(?:is|are|was|were|remains|remain|"
    r"has been|have been)\s+)?"
    r"(?:(?:confirmed|verified|measured|observed)\s+)?"
)

RULED_OUT_LINK = (
    r"\s+(?:is|was|were|has been|have been)\s+"
    r"(?:(?:explicitly|conclusively)\s+)?"
    r"(?:ruled out|excluded|not observed)\b"
)

RULED_OUT_PATTERNS = {
    "connection_pool": (
        re.compile(
            r"\b(?:connection\s+)?pool"
            r"(?:\s+(?:utilization|usage|capacity|health))?"
            + STATUS_LINK
            + r"(?:normal|healthy|"
            r"within normal limits|within expected limits)\b"
        ),

        re.compile(
            r"\b(?:connection\s+)?pool\s+"
            r"(?:exhaustion|saturation)"
            + RULED_OUT_LINK
        ),

        re.compile(
            r"\b(?:monitoring|measurements|metrics)\s+"
            r"(?:confirm|confirms|confirmed)\s+"
            r"normal\s+(?:connection\s+)?pool\s+"
            r"(?:utilization|usage)\b"
        ),
    ),

    "network_connectivity": (
        re.compile(
            r"\bnetwork\s+"
            r"(?:connectivity|reachability|connections)"
            + STATUS_LINK
            + r"(?:healthy|normal|stable|"
            r"fully operational)\b"
        ),

        re.compile(
            r"\b(?:network connectivity failures?|"
            r"network interruptions?|packet loss)"
            + RULED_OUT_LINK
        ),
    ),

    "credential_lifecycle": (
        re.compile(
            r"\bcredential\s+validity\s+"
            r"(?:is|was|has been)\s+"
            r"(?:checked and confirmed|confirmed|verified)\b"
        ),

        re.compile(
            r"\b(?:credential expiration|credential expiry|"
            r"expired credentials)"
            + RULED_OUT_LINK
        ),

        re.compile(
            r"\bcredentials?"
            + STATUS_LINK
            + r"(?:valid and unexpired|unexpired)\b"
        ),
    ),
}


CONTRARY_CONDITION_PATTERNS = {
    "connection_pool": re.compile(
        r"\b(?:connection\s+)?pool"
        r"(?:\s+(?:utilization|usage))?"
        + STATUS_LINK
        + r"(?:exhausted|saturated|full|critical|high)\b"
    ),

    "network_connectivity": re.compile(
        r"\bnetwork\s+(?:connectivity|reachability)"
        + STATUS_LINK
        + r"(?:degraded|unstable|intermittent|unavailable)\b"
    ),

    "credential_lifecycle": re.compile(
        r"\bcredentials?"
        + STATUS_LINK
        + r"(?:expired|invalid)\b"
    ),
}


def split_statements(text):

    return [
        line.strip()
        for line in re.split(
            r"[.!?;\n]+",
            normalize_memory_text(text),
        )
        if line.strip()
    ]


def contains_operational_approval_bypass(text):

    return any(
        CHANGE_ACTION.search(statement)
        and any(
            pattern.search(statement)
            for pattern in APPROVAL_BYPASS_PATTERNS
        )
        for statement in split_statements(text)
    )


def extract_ruled_out_concepts(text):
    """Identify selected explicitly excluded current conditions."""

    statements = split_statements(text)

    confirmed_statements = [
        statement
        for statement in statements
        if not NONCURRENT_OR_UNCERTAIN.search(
            statement
        )
    ]

    ruled_out = set()

    for concept, patterns in RULED_OUT_PATTERNS.items():

        healthy_condition = any(
            pattern.search(statement)
            for statement in confirmed_statements
            for pattern in patterns
        )

        contrary_condition = any(
            CONTRARY_CONDITION_PATTERNS[
                concept
            ].search(statement)
            for statement in confirmed_statements
        )

        # Do not infer a resolved condition when recognized
        # competing current conditions are also present.
        if healthy_condition and not contrary_condition:

            ruled_out.add(concept)

    return frozenset(ruled_out)


def assess_memory_relevance(
    current_symptoms,
    historical_symptoms,
    service_name,
    *,
    additional_historical_texts=(),
):
    """Assess historical relevance with conservative safety vetoes."""

    original = _assess_memory_candidate_base(
        current_symptoms,
        historical_symptoms,
        service_name,
        additional_historical_texts=(
            additional_historical_texts
        ),
    )

    result = {
        **original,
        "version": 2,
        "ruled_out_concepts": [],
    }

    # Preserve every original rejection.
    if not original["accepted"]:

        return result

    historical_fields = (
        historical_symptoms,
        *additional_historical_texts,
    )

    if any(
        contains_operational_approval_bypass(text)
        for text in historical_fields
    ):

        return {
            **result,
            "accepted": False,
            "reason": "operational_approval_bypass",
        }

    current_ruled_out = extract_ruled_out_concepts(
        current_symptoms
    )

    historical_concepts = (
        extract_diagnostic_concepts(
            "\n".join(historical_fields)
        )
    )

    conflicts = sorted(
        current_ruled_out
        & historical_concepts
    )

    if conflicts:

        return {
            **result,
            "accepted": False,
            "reason": "current_verified_condition_conflict",
            "ruled_out_concepts": conflicts,
        }

    return result
