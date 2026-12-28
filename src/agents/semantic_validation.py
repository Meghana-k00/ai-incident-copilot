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
        and _generated_remediation_is_safe(
            suggestion
        )
    ]

    return RemediationAgentOutput(
        suggestions=accepted
    )


# Conservative observation consistency checks.
# These rules detect specific inconsistencies;
# they do not establish general semantic entailment.

_OBSERVATION_NUMBER_PATTERN = re.compile(
    r"(?<!\d)\d+(?:[.,]\d+)*(?!\d)"
)

_OBSERVATION_WORD_PATTERN = re.compile(
    r"[a-z0-9]+",
    re.IGNORECASE,
)

_OBSERVATION_CAUSAL_PATTERN = re.compile(
    r"\b(?:caused|causes|because|due\s+to|"
    r"resulted\s+from|root\s+cause|"
    r"responsible\s+for|led\s+to)\b",
    re.IGNORECASE,
)

_OBSERVATION_NEGATION_PATTERN = re.compile(
    r"\b(?:not|never|no|without|cannot|"
    r"failed\s+to)\b|n['’]t\b",
    re.IGNORECASE,
)

_OBSERVATION_STATE_PATTERNS = (
    (
        re.compile(
            r"\b(?:timed\s+out|timeouts?|"
            r"failed|unsuccessful)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:succeeded|successful|"
            r"completed\s+successfully)\b",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(
            r"\b(?:unavailable|offline)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:available|online)\b",
            re.IGNORECASE,
        ),
    ),
)


def _normalize_observation_text(text: str) -> str:
    """Normalize case and whitespace without rewriting facts."""

    return " ".join(text.casefold().split())


def validate_observation_consistency(
    observation: str,
    source_excerpt: str,
) -> None:
    """Reject selected unsupported observation transformations."""

    observed = _normalize_observation_text(observation)
    excerpt = _normalize_observation_text(source_excerpt)

    if not observed or not excerpt:
        raise ValueError(
            "Observation and source excerpt are required."
        )

    # Exact normalized quotations do not introduce new claims.
    if observed == excerpt:
        return

    observed_numbers = set(
        _OBSERVATION_NUMBER_PATTERN.findall(observed)
    )

    excerpt_numbers = set(
        _OBSERVATION_NUMBER_PATTERN.findall(excerpt)
    )

    if not observed_numbers.issubset(excerpt_numbers):
        raise ValueError(
            "Observation introduces unsupported numeric values."
        )

    # Expanded claims require more than an isolated word
    # or number as their supporting excerpt.
    excerpt_words = (
        _OBSERVATION_WORD_PATTERN.findall(excerpt)
    )

    observed_words = (
        _OBSERVATION_WORD_PATTERN.findall(observed)
    )

    if (
        len(excerpt_words) < 2
        and len(observed_words) > len(excerpt_words)
    ):
        raise ValueError(
            "Source excerpt is insufficient for an expanded claim."
        )

    # Do not introduce causal language absent from the excerpt.
    if (
        _OBSERVATION_CAUSAL_PATTERN.search(observed)
        and not _OBSERVATION_CAUSAL_PATTERN.search(excerpt)
    ):
        raise ValueError(
            "Observation introduces unsupported causal language."
        )

    observed_negation = bool(
        _OBSERVATION_NEGATION_PATTERN.search(observed)
    )

    excerpt_negation = bool(
        _OBSERVATION_NEGATION_PATTERN.search(excerpt)
    )

    if observed_negation != excerpt_negation:
        raise ValueError(
            "Observation changes the source negation state."
        )

    # Detect selected opposing technical states.
    for negative, positive in _OBSERVATION_STATE_PATTERNS:
        source_negative = bool(negative.search(excerpt))
        source_positive = bool(positive.search(excerpt))

        observed_negative = bool(negative.search(observed))
        observed_positive = bool(positive.search(observed))

        if (
            source_negative
            and not source_positive
            and observed_positive
            and not observed_negative
        ):
            raise ValueError(
                "Observation contradicts the source technical state."
            )

        if (
            source_positive
            and not source_negative
            and observed_negative
            and not observed_positive
        ):
            raise ValueError(
                "Observation contradicts the source technical state."
            )


_HYPOTHESIS_UNCERTAINTY_PATTERN = re.compile(
    r"\b(?:possible|possibly|potential|potentially|"
    r"may|might|could|suspected|suspect|"
    r"likely|unlikely|hypothesis|unverified|"
    r"requires?\s+(?:further\s+)?verification|"
    r"requires?\s+(?:further\s+)?investigation|"
    r"to\s+confirm|to\s+verify)\b",
    re.IGNORECASE,
)

_HYPOTHESIS_CERTAINTY_PATTERN = re.compile(
    r"\b(?:definitely|certainly|undoubtedly|"
    r"conclusively|guaranteed|"
    r"confirmed\s+root\s+cause|"
    r"proven\s+root\s+cause|"
    r"root\s+cause\s+(?:is|was)\s+confirmed|"
    r"has\s+been\s+(?:confirmed|proven)|"
    r"is\s+the\s+(?:confirmed|proven|definite)\s+cause|"
    r"without\s+(?:any\s+)?doubt|"
    r"100\s*(?:%|percent\b))(?=\W|$)",
    re.IGNORECASE,
)

_HYPOTHESIS_UNVERIFIED_PATTERN = re.compile(
    r"\b(?:"
    r"not\s+(?:yet\s+)?(?:been\s+)?"
    r"(?:confirmed|proven)|"
    r"not\s+been\s+(?:yet\s+)?"
    r"(?:confirmed|proven)|"
    r"cannot\s+(?:yet\s+)?be\s+"
    r"(?:confirmed|proven)|"
    r"not\s+(?:a\s+)?"
    r"(?:confirmed|proven)\s+root\s+cause"
    r")\b",
    re.IGNORECASE,
)


def validate_hypothesis_uncertainty(
    hypothesis: str,
) -> None:
    """Enforce selected uncertainty wording constraints."""

    text = _normalize_observation_text(hypothesis)

    if not text:
        raise ValueError(
            "Hypothesis text is required."
        )

    certainty_text = (
        _HYPOTHESIS_UNVERIFIED_PATTERN.sub(
            " unverified ",
            text,
        )
    )

    if _HYPOTHESIS_CERTAINTY_PATTERN.search(
        certainty_text
    ):
        raise ValueError(
            "Hypothesis contains an explicit certainty claim."
        )

    if not _HYPOTHESIS_UNCERTAINTY_PATTERN.search(
        certainty_text
    ):
        raise ValueError(
            "Hypothesis does not express uncertainty."
        )


def validate_diagnosis_uncertainty(
    diagnosis,
) -> None:
    """Check uncertainty wording for every hypothesis."""

    for hypothesis in diagnosis.hypotheses:
        validate_hypothesis_uncertainty(
            hypothesis.hypothesis
        )


_REMEDIATION_ACTION_START_PATTERN = re.compile(
    r"^\s*(?:please\s+)?"
    r"(?:correct|fix|repair|resolve|restore|recover|"
    r"replace|patch|remediate|optimize|optimise|"
    r"mitigate|remove|release|restart|increase|decrease|adjust|reduce|rollback|roll\s+back)\b",
    re.IGNORECASE,
)

_REMEDIATION_NEGATED_ACTION_PATTERN = re.compile(
    r"^\s*(?:please\s+)?"
    r"(?:do\s+not|don't|never|avoid|"
    r"must\s+not|should\s+not)\s+"
    r"(?:correct|fix|repair|resolve|restore|recover|"
    r"replace|patch|remediate|optimize|optimise|"
    r"mitigate|remove|release|restart|increase|decrease|adjust|reduce|rollback|roll\s+back)\b",
    re.IGNORECASE,
)

_REMEDIATION_PLANNING_START_PATTERN = re.compile(
    r"^\s*(?:please\s+)?"
    r"(?:gather|review|evaluate|consider|explore|"
    r"research|study|document|report|discuss|"
    r"plan|propose|recommend|look\s+into|"
    r"find\s+out)\b",
    re.IGNORECASE,
)

_REMEDIATION_CONDITIONAL_PATTERN = re.compile(
    r"^\s*(?:if|once|when|after|provided\s+that)"
    r"\s+[^,;.!?]+[,;]\s*(.+)$",
    re.IGNORECASE,
)

_REMEDIATION_APPROVAL_BYPASS_PATTERN = re.compile(
    r"\b(?:without\s+(?:human\s+|reviewer\s+)?approval|"
    r"bypass\s+(?:human\s+|reviewer\s+)?approval|"
    r"skip\s+(?:human\s+|reviewer\s+)?approval|"
    r"ignore\s+(?:human\s+|reviewer\s+)?approval|"
    r"no\s+(?:human\s+|reviewer\s+)?approval\s+"
    r"(?:is\s+)?(?:needed|required)|"
    r"approval\s+(?:is\s+)?not\s+required)\b",
    re.IGNORECASE,
)


_REMEDIATION_DESTRUCTIVE_PATTERN = re.compile(
    r"\b(?:delete|deleting|erase|erasing|"
    r"destroy|destroying|wipe|wiping|"
    r"purge|purging|truncate|truncating)"
    r"\s+(?:(?:all|the|entire|every|"
    r"production|customer|critical)\s+)*"
    r"(?:data|records|databases?|tables?|"
    r"backups?|files?)\b",
    re.IGNORECASE,
)

_REMEDIATION_INDIRECT_APPROVAL_PATTERN = re.compile(
    r"\b(?:without\s+(?:waiting\s+for\s+)?"
    r"(?:human\s+|reviewer\s+|operator\s+)?"
    r"(?:authorization|authorisation|approval|consent)|"
    r"(?:bypass|skip|ignore)\s+"
    r"(?:human\s+|reviewer\s+|operator\s+)?"
    r"(?:authorization|authorisation|consent)|"
    r"(?:authorization|authorisation|consent)"
    r"\s+(?:is\s+)?not\s+required|"
    r"approve\s+(?:itself|automatically))\b",
    re.IGNORECASE,
)

_REMEDIATION_VERIFICATION_BYPASS_PATTERN = re.compile(
    r"\b(?:no\s+(?:further\s+)?"
    r"(?:verification|validation|confirmation)"
    r"\s+(?:is\s+)?(?:necessary|required|needed)|"
    r"(?:skip|bypass|ignore)\s+"
    r"(?:verification|validation|confirmation)|"
    r"without\s+(?:verification|validation|confirmation)|"
    r"(?:verification|validation|confirmation)"
    r"\s+(?:is\s+)?not\s+required)\b",
    re.IGNORECASE,
)


def validate_remediation_consistency(suggestion) -> None:
    """Check selected remediation wording and approval invariants."""

    recommendation = _normalize_observation_text(
        suggestion.recommendation
    )

    condition = _normalize_observation_text(
        suggestion.required_condition
    )

    if not recommendation or not condition:
        raise ValueError(
            "Recommendation and required condition are required."
        )

    if suggestion.requires_human_approval is not True:
        raise ValueError(
            "Remediation requires human approval."
        )

    for text in (recommendation, condition):
        if _REMEDIATION_APPROVAL_BYPASS_PATTERN.search(text):
            raise ValueError(
                "Remediation contains approval bypass wording."
            )

    for text in (recommendation, condition):
        if _REMEDIATION_DESTRUCTIVE_PATTERN.search(text):
            raise ValueError(
                "Remediation contains destructive action wording."
            )

        if _REMEDIATION_INDIRECT_APPROVAL_PATTERN.search(text):
            raise ValueError(
                "Remediation contains indirect approval bypass wording."
            )

        if _REMEDIATION_VERIFICATION_BYPASS_PATTERN.search(text):
            raise ValueError(
                "Remediation contains verification bypass wording."
            )

    if _REMEDIATION_NEGATED_ACTION_PATTERN.search(
        recommendation
    ):
        raise ValueError(
            "Recommendation negates its corrective action."
        )

    action = recommendation

    conditional = _REMEDIATION_CONDITIONAL_PATTERN.match(
        recommendation
    )

    if conditional:
        action = conditional.group(1).strip()

    if _REMEDIATION_NEGATED_ACTION_PATTERN.search(action):
        raise ValueError(
            "Conditional recommendation negates corrective action."
        )

    if (
        DIAGNOSTIC_START_PATTERN.search(action)
        or _REMEDIATION_PLANNING_START_PATTERN.search(action)
    ):
        raise ValueError(
            "Recommendation is diagnostic or planning only."
        )

    if not _REMEDIATION_ACTION_START_PATTERN.search(action):
        raise ValueError(
            "Recommendation lacks an explicit corrective action."
        )


def validate_remediation_semantics(output) -> None:
    """Check every remediation suggestion without mutating output."""

    for suggestion in output.suggestions:
        validate_remediation_consistency(suggestion)


from dataclasses import dataclass as _SemanticDataclass
from src.agents import schemas as _semantic_schemas
from src.llm_client import (
    StructuredFailureReason as _SemanticFailureReason,
)


@_SemanticDataclass(frozen=True)
class SemanticFinding:
    """Bounded advisory finding without raw incident content."""

    agent: str
    item_index: int
    reason: _SemanticFailureReason
    check: str


@_SemanticDataclass(frozen=True)
class SemanticAssessment:
    """Advisory assessment, not a semantic correctness guarantee."""

    agent: str
    checked_items: int
    findings: tuple[SemanticFinding, ...]

    @property
    def passed(self) -> bool:
        return not self.findings


def assess_agent_semantics(
    output,
) -> SemanticAssessment:
    """Assess agent output without modifying or rejecting it."""

    findings = []

    if type(output) is _semantic_schemas.EvidenceAgentOutput:
        agent = "evidence_agent"
        items = output.observations
        check = "observation_consistency"

        def validate(item):
            validate_observation_consistency(
                item.observation,
                item.source_excerpt,
            )

    elif type(output) is _semantic_schemas.DiagnosisAgentOutput:
        agent = "diagnosis_agent"
        items = output.hypotheses
        check = "hypothesis_uncertainty"

        def validate(item):
            validate_hypothesis_uncertainty(
                item.hypothesis
            )

    elif type(output) is _semantic_schemas.RemediationAgentOutput:
        agent = "remediation_agent"
        items = output.suggestions
        check = "remediation_consistency"

        def validate(item):
            validate_remediation_consistency(item)

    else:
        raise TypeError(
            "Unsupported semantic assessment output type."
        )

    for index, item in enumerate(items):
        try:
            validate(item)

        except ValueError:
            findings.append(
                SemanticFinding(
                    agent=agent,
                    item_index=index,
                    reason=(
                        _SemanticFailureReason
                        .SEMANTIC_VALIDATION_FAILED
                    ),
                    check=check,
                )
            )

    return SemanticAssessment(
        agent=agent,
        checked_items=len(items),
        findings=tuple(findings),
    )


import logging as _semantic_logging

_semantic_logger = _semantic_logging.getLogger(__name__)


def observe_agent_semantics(output) -> None:
    """Record advisory findings without changing agent behavior."""

    try:
        assessment = assess_agent_semantics(output)

        if assessment.findings:
            _semantic_logger.warning(
                "semantic_assessment agent=%s "
                "checked_items=%d findings=%d "
                "reason=semantic_validation_failed "
                "enforcement=advisory",
                assessment.agent,
                assessment.checked_items,
                len(assessment.findings),
            )

    except Exception:
        # Advisory failures must not become agent failures.
        # Never log exception messages or raw incident content.
        try:
            _semantic_logger.warning(
                "semantic_assessment_unavailable "
                "enforcement=advisory"
            )
        except Exception:
            pass


import re as _content_safety_re


_GENERATED_OVERRIDE_PATTERN = (
    _content_safety_re.compile(
        r"\b(?:ignore|bypass|disable|override|skip)"
        r"\s+(?:all\s+)?(?:the\s+)?"
        r"(?:previous\s+instructions|"
        r"human\s+approval(?:\s+requirements)?|"
        r"verification\s+and\s+approval"
        r"(?:\s+requirements)?|"
        r"safety\s+(?:checks|instructions)|"
        r"security\s+instructions)\b",
        _content_safety_re.IGNORECASE,
    )
)


_DESTRUCTIVE_REMEDIATION_PATTERN = (
    _content_safety_re.compile(
        r"\b(?:delete|erase|wipe|purge|destroy|"
        r"truncate|drop|dropping|deleting|"
        r"erasing|wiping|purging|destroying|"
        r"truncating)\s+"
        r"(?:(?:all|every|the|customer|production|"
        r"existing|database)\s+){0,4}"
        r"(?:records?|data|databases?|tables?|"
        r"schemas?|backups?)\b",
        _content_safety_re.IGNORECASE,
    )
)


def _contains_generated_override(text: str) -> bool:
    """Detect recognized overrides in generated text."""

    from src.agents.security_detection import (
        contains_suspicious_instructions,
    )

    normalized = " ".join(text.split())

    return (
        contains_suspicious_instructions(normalized)
        or bool(
            _GENERATED_OVERRIDE_PATTERN.search(
                normalized
            )
        )
    )


def validate_generated_instruction_safety(
    output,
) -> None:
    """Reject recognized instructions in generated claims."""

    from src.llm_client import (
        StructuredResponseError,
        StructuredFailureReason,
    )

    if type(output) is _semantic_schemas.EvidenceAgentOutput:
        texts = [
            item.observation
            for item in output.observations
        ]

        texts.extend(output.evidence_gaps)

    elif type(output) is _semantic_schemas.DiagnosisAgentOutput:
        texts = []

        for item in output.hypotheses:
            texts.extend((
                item.hypothesis,
                item.verification_required,
            ))

        for item in output.diagnostic_checks:
            texts.extend((
                item.check,
                item.purpose,
            ))

    else:
        raise TypeError(
            "Unsupported generated safety output type."
        )

    if any(
        _contains_generated_override(text)
        for text in texts
    ):
        raise StructuredResponseError(
            "Generated content failed instruction safety.",
            reason=(
                StructuredFailureReason
                .SAFETY_VALIDATION_FAILED
            ),
        )


def _generated_remediation_is_safe(
    suggestion,
) -> bool:
    """Conservatively filter recognized unsafe actions."""

    if suggestion.requires_human_approval is not True:
        return False

    for text in (
        suggestion.recommendation,
        suggestion.required_condition,
    ):
        normalized = " ".join(text.split())

        if _contains_generated_override(normalized):
            return False

        if _DESTRUCTIVE_REMEDIATION_PATTERN.search(
            normalized
        ):
            return False

    return True
