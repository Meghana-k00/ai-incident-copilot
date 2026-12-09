"""Lightweight semantic guardrails for agent recommendations."""

import re

from src.agents.schemas import RemediationAgentOutput


DIAGNOSTIC_START_PATTERN = re.compile(
    r"^\s*(?:please\s+)?"
    r"(?:verify|inspect|investigate|check|monitor|"
    r"examine|diagnose|determine|confirm|assess|"
    r"analyze|analyse|measure|collect|identify)\b",
    re.IGNORECASE,
)


CORRECTIVE_ACTION_PATTERN = re.compile(
    r"\b(?:correct|fix|repair|resolve|restore|"
    r"recover|replace|patch|remediate|optimize|"
    r"optimise|mitigate|remove|release|rollback|"
    r"roll\s+back)\b",
    re.IGNORECASE,
)


def is_diagnostic_only(recommendation: str) -> bool:
    """Detect obvious diagnostic-only recommendations."""

    text = recommendation.strip()

    if not text:
        return True

    if DIAGNOSTIC_START_PATTERN.search(text):
        return True

    return not bool(
        CORRECTIVE_ACTION_PATTERN.search(text)
    )


def filter_remediation_suggestions(
    output: RemediationAgentOutput,
) -> RemediationAgentOutput:
    """Remove recommendations failing the lexical guardrail."""

    accepted = [
        suggestion.model_copy(deep=True)
        for suggestion in output.suggestions
        if not is_diagnostic_only(
            suggestion.recommendation
        )
    ]

    return RemediationAgentOutput(
        suggestions=accepted
    )