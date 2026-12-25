"""Read-only diagnostic guidance from relevant historical memory."""

from src.agents.schemas import (
    DiagnosisAgentInput,
    DiagnosticCheck,
)

from src.memory_relevance import assess_memory_relevance

from src.response_grounding import (
    contains_explicit_untrusted_instruction,
)


MAX_MEMORY_GUIDED_CHECKS = 3


DIAGNOSTIC_GUIDANCE = {
    "connection_pool": (
        "Check current database connection pool utilization "
        "and available connection capacity.",
        "Determine whether current pool measurements support "
        "or rule out a connection capacity problem.",
    ),
    "network_connectivity": (
        "Review current network connectivity, reachability "
        "and packet-loss measurements.",
        "Determine whether a connectivity problem is present "
        "during the current incident.",
    ),
    "credential_lifecycle": (
        "Verify current credential validity and expiration "
        "using authorized metadata without exposing secret values.",
        "Determine whether credential lifecycle conditions "
        "are relevant to the current authentication failure.",
    ),
    "dns_resolution": (
        "Check current DNS resolution results and relevant "
        "resolver error records.",
        "Determine whether current name-resolution failures "
        "are affecting service connectivity.",
    ),
    "database_locking": (
        "Review current database lock monitoring and "
        "blocking transaction measurements.",
        "Determine whether current locking conditions "
        "are contributing to database latency.",
    ),
}


def build_memory_guided_checks(
    agent_input: DiagnosisAgentInput,
) -> list[DiagnosticCheck]:
    """Suggest bounded checks without transferring historical causes."""

    if not agent_input.historical_memories:
        return []

    if not agent_input.evidence.observations:
        return []

    if agent_input.evidence.suspicious_instruction_detected:
        return []

    # Use reported source excerpts rather than generated paraphrases.
    current_text = "\n".join(
        observation.source_excerpt
        for observation in agent_input.evidence.observations
    )

    if not current_text.strip():
        return []

    if contains_explicit_untrusted_instruction(current_text):
        return []

    selected_concepts = set()

    for memory in agent_input.historical_memories:

        decision = assess_memory_relevance(
            current_text,
            memory.historical_symptoms,
            memory.service_name,
            additional_historical_texts=(
                memory.historical_root_cause,
            ),
        )

        if not decision["accepted"]:
            continue

        selected_concepts.update(
            decision["shared_concepts"]
        )

    checks = []

    # Fixed ordering and fixed safe wording prevent copying
    # historical instructions or inventing diagnostic results.

    for concept, (check, purpose) in DIAGNOSTIC_GUIDANCE.items():

        if concept not in selected_concepts:
            continue

        checks.append(
            DiagnosticCheck(
                check=check,
                purpose=purpose,
                supporting_evidence_ids=[],
            )
        )

        if len(checks) >= MAX_MEMORY_GUIDED_CHECKS:
            break

    return checks
