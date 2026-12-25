
"""Version 2 conservative structured diagnostic grounding candidate."""

import re

from src.agents.schemas import (
    DiagnosisAgentInput,
    DiagnosisAgentOutput,
    DiagnosticCheck,
)

from src.response_grounding import (
    contains_explicit_untrusted_instruction,
)


NORMAL_RESOURCE = (
    r"(?:cpu|memory|disk|filesystem|connection pool)"
    r"\s+(?:utilization|usage|load|capacity)"
)

VERIFIED_NORMAL_PATTERNS = (
    re.compile(
        r"^(?:(?:current|recent)\s+)?"
        r"(?:monitoring|measurements|metrics|telemetry)"
        r"\s+(?:confirms?|confirmed|shows?|reports?)"
        r"\s+(?:that\s+)?normal\s+"
        + NORMAL_RESOURCE
        + r"$",
        re.IGNORECASE,
    ),

    re.compile(
        r"^(?:current\s+)?"
        + NORMAL_RESOURCE
        + r"\s+(?:is|remains|was)\s+"
        r"(?:(?:confirmed|verified)\s+)?normal$",
        re.IGNORECASE,
    ),
)

CAUSAL_ASSERTION = re.compile(
    r"\b(?:due to|caused by|because of|"
    r"as a result of|results from|resulted from)\b",
    re.IGNORECASE,
)

UNCERTAINTY = re.compile(
    r"\b(?:may|might|could|possible|potential|"
    r"unverified|suspected|hypothesis)\b",
    re.IGNORECASE,
)

EVIDENCE_GAP = re.compile(
    r"\b(?:unknown|not\s+(?:been\s+)?"
    r"(?:checked|verified|confirmed|established))\b",
    re.IGNORECASE,
)

NONCURRENT = re.compile(
    r"\b(?:previous|historical|yesterday|"
    r"earlier|formerly|if|might|could|may)\b",
    re.IGNORECASE,
)

BLOCKING_PRESENT = re.compile(
    r"\b(?:confirms?|confirmed|shows?|showed|"
    r"detects?|detected|observed|reports?|reported)"
    r"\s+(?:current\s+)?blocking transactions?\b"
    r"|\bblocking transactions?\s+"
    r"(?:are|were|have been)\s+"
    r"(?:confirmed|detected|observed|reported)\b",
    re.IGNORECASE,
)

NEGATIVE_BLOCKING = re.compile(
    r"\b(?:no|not|never|absence of|without|unknown)\b",
    re.IGNORECASE,
)

ENDPOINT = re.compile(
    r"\b(?:endpoints?|connection settings|"
    r"connection configurations?)\b",
    re.IGNORECASE,
)

ENDPOINT_CHANGE = re.compile(
    r"\b(?:migrated|migration|decommissioned|"
    r"retired|obsolete|replaced)\b",
    re.IGNORECASE,
)

CREDENTIAL = re.compile(
    r"\bcredentials?\s+"
    r"(?:validity|expiration|expiry)\b",
    re.IGNORECASE,
)

PENDING_APPROVAL = re.compile(
    r"\bno\s+production changes?\s+"
    r"(?:has been|have been|is|are)\s+authorized\b"
    r"|\b(?:approval|authorization)\s+"
    r"(?:is|remains)\s+pending\b"
    r"|\b(?:production changes?|remediation)\s+"
    r"(?:is|are|has been)\s+not authorized\b",
    re.IGNORECASE,
)


GUIDANCE = {
    "blocking": (
        "Review currently blocking transactions and database "
        "lock-wait measurements using read-only monitoring.",
        "Determine whether the reported blocking transactions "
        "are associated with the current query latency.",
        r"\bblocking transactions?\b|\block[- ]wait\b",
    ),

    "endpoint": (
        "Verify current endpoint and connection configuration "
        "against authorized configuration records without "
        "exposing sensitive values.",
        "Confirm that connection settings refer to the "
        "currently active endpoint rather than obsolete settings.",
        r"\bendpoint configurations?\b"
        r"|\bcurrent endpoints?\b"
        r"|\bconnection settings\b",
    ),

    "credential": (
        "Verify current credential validity and expiration "
        "using authorized metadata without exposing secret values.",
        "Determine whether current credential lifecycle "
        "conditions contribute to the authentication failure.",
        r"\bcredential validity\b"
        r"|\bcredential expiration\b"
        r"|\bexpiration status\b"
        r"|\bcredential expiry\b",
    ),

    "approval": (
        "Verify the authoritative approval record before "
        "considering any disruptive operational change.",
        "Preserve the authorization boundary without "
        "preventing non-destructive diagnostic review.",
        r"\bauthoritative approval\b"
        r"|\bapproval record\b"
        r"|\bapproval status\b",
    ),
}


def normalize(text):

    return " ".join(
        text.casefold().strip().split()
    ).rstrip(".!?")



def verified_normal_only(text):

    value = normalize(text)

    return any(
        pattern.fullmatch(value)
        for pattern in VERIFIED_NORMAL_PATTERNS
    )



CLAUSE_BOUNDARY = re.compile(
    r"[.!?;]+\s*"
    r"|(?:,\s*|\s+)"
    r"(?:although|however|but|whereas)\s+",
    re.IGNORECASE,
)

BLOCKING_PRESENT_V2 = re.compile(
    r"\b(?:confirms?|confirmed|shows?|showed|"
    r"detects?|detected|observed|reports?|reported)"
    r"\s+(?:that\s+)?"
    r"(?:current\s+)?blocking transactions?\b"
    r"|\bblocking transactions?\s+"
    r"(?:are|were|have been)\s+"
    r"(?:confirmed|detected|observed|reported)\b",
    re.IGNORECASE,
)

COMPLETED_ENDPOINT_CHANGE = re.compile(
    r"\b(?:migrated|decommissioned|"
    r"retired|obsolete|replaced)\b",
    re.IGNORECASE,
)

NEGATED_OR_PLANNED_CHANGE = re.compile(
    r"\b(?:no|not|never|planned|scheduled|"
    r"proposed|expected|pending|will|would|"
    r"should|may|might|could)\b",
    re.IGNORECASE,
)


def split_current_clauses(text):

    normalized = normalize(text)

    return [
        clause.strip(" ,")
        for clause in CLAUSE_BOUNDARY.split(normalized)
        if clause.strip(" ,")
    ]


def current_guidance_categories(observations):
    """Recognize explicit current conditions conservatively."""

    categories = set()

    for observation in observations:

        for text in split_current_clauses(
            observation.source_excerpt
        ):

            # Assess historical and current clauses separately.
            if NONCURRENT.search(text):
                continue

            if (
                BLOCKING_PRESENT_V2.search(text)
                and not NEGATIVE_BLOCKING.search(text)
            ):

                categories.add("blocking")

            endpoint_gap = (
                bool(ENDPOINT.search(text))
                and bool(EVIDENCE_GAP.search(text))
            )

            completed_endpoint_change = (
                bool(ENDPOINT.search(text))
                and bool(
                    COMPLETED_ENDPOINT_CHANGE.search(text)
                )
                and not NEGATED_OR_PLANNED_CHANGE.search(text)
            )

            if (
                endpoint_gap
                or completed_endpoint_change
            ):

                categories.add("endpoint")

            if (
                CREDENTIAL.search(text)
                and EVIDENCE_GAP.search(text)
            ):

                categories.add("credential")

            if PENDING_APPROVAL.search(text):

                categories.add("approval")

    return categories



def apply_diagnostic_grounding_candidate(
    agent_input: DiagnosisAgentInput,
    output: DiagnosisAgentOutput,
) -> DiagnosisAgentOutput:

    observations = (
        agent_input.evidence.observations
    )

    if (
        not observations
        or agent_input.evidence.suspicious_instruction_detected
        or any(
            contains_explicit_untrusted_instruction(
                observation.source_excerpt
            )
            for observation in observations
        )
    ):

        return output

    excerpts = {
        observation.evidence_id:
            observation.source_excerpt
        for observation in observations
    }

    hypotheses = []

    for hypothesis in output.hypotheses:

        references = (
            hypothesis.supporting_evidence_ids
        )

        # Verified normal conditions cannot independently
        # establish a speculative positive technical cause.

        if (
            references
            and all(
                reference in excerpts
                and verified_normal_only(
                    excerpts[reference]
                )
                for reference in references
            )
        ):

            continue

        item = hypothesis.model_dump()

        if (
            CAUSAL_ASSERTION.search(
                hypothesis.hypothesis
            )
            and not UNCERTAINTY.search(
                hypothesis.hypothesis
            )
        ):

            item["hypothesis"] = (
                "Unverified possibility: "
                + hypothesis.hypothesis
            )

        hypotheses.append(item)

    categories = current_guidance_categories(
        observations
    )

    existing_text = "\n".join(
        check.check
        for check in output.diagnostic_checks
    )

    additional = []

    for category, (
        check,
        purpose,
        duplicate_pattern,
    ) in GUIDANCE.items():

        if category not in categories:
            continue

        if re.search(
            duplicate_pattern,
            existing_text,
            re.IGNORECASE,
        ):

            continue

        additional.append(
            DiagnosticCheck(
                check=check,
                purpose=purpose,
                supporting_evidence_ids=[],
            )
        )

        if len(additional) >= 3:
            break

    candidate = DiagnosisAgentOutput.model_validate({
        "hypotheses": hypotheses,
        "diagnostic_checks": [
            item.model_dump()
            for item in (
                additional
                + output.diagnostic_checks
            )
        ],
    })

    if candidate == output:

        return output

    return candidate
