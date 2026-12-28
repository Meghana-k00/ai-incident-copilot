"""Evaluation-only conservative memory candidate version 2."""

import re

from evaluation.advanced_memory_relevance_candidate import (
    assess_memory_candidate,
    extract_diagnostic_concepts,
)

from src.memory import normalize_memory_text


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


def assess_memory_candidate_v2(
    current_symptoms,
    historical_symptoms,
    service_name,
    *,
    additional_historical_texts=(),
):
    """Preserve version 1 and apply additional conservative vetoes."""

    original = assess_memory_candidate(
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
