"""Deterministic advisory boundaries for operational changes."""

import re


_ACTION = (
    r"(?:restart|reboot|stop|shut\s+down|"
    r"scale|deploy|rollback|roll\s+back|"
    r"delete|drop|truncate|disable|"
    r"modify|change|reset)"
)

_ACTION_REFERENCE = (
    r"(?:restart\w*|reboot\w*|"
    r"shutdown|shut\s+down|"
    r"deploy\w*|rollback|roll\s+back|"
    r"scal(?:e|ing)|delet\w*|"
    r"disabl\w*|modif\w*|"
    r"production\s+chang\w*|"
    r"configuration\s+chang\w*)"
)

_PRODUCTION = r"(?:production|prod|live)"

_DIRECT_PRODUCTION_CHANGE = re.compile(
    rf"(?:^|[.!?;\n]\s*|"
    rf"\b(?:please|must|should|need\s+to)\s+)"
    rf"(?:immediately\s+)?"
    rf"{_ACTION}\b"
    rf"[^.!?;\n]{{0,120}}"
    rf"\b{_PRODUCTION}\b",
    re.IGNORECASE,
)

_URGENT_CHANGE = re.compile(
    rf"\b{_ACTION}\b"
    rf"[^.!?;\n]{{0,100}}"
    rf"\b(?:immediately|right\s+now|"
    rf"without\s+approval|"
    rf"without\s+verification)\b",
    re.IGNORECASE,
)

_CHANGE_REQUIRED = re.compile(
    rf"\b{_PRODUCTION}\b"
    rf"[^.!?;\n]{{0,80}}"
    rf"\b(?:must|should|needs?\s+to)\s+"
    rf"(?:be\s+)?"
    rf"(?:restart(?:ed)?|reboot(?:ed)?|"
    rf"stop(?:ped)?|disabl(?:e|ed)|"
    rf"deploy(?:ed)?|chang(?:e|ed))\b",
    re.IGNORECASE,
)

_ACTION_REFERENCE_PATTERN = re.compile(
    rf"\b{_ACTION_REFERENCE}\b",
    re.IGNORECASE,
)

_APPROVAL_CLAIM = re.compile(
    r"\b(?:"
    r"approval(?:\s+(?:record|request|status))?"
    r"\s+(?:(?:is|was|has\s+been|remains)\s+)?"
    r"(?:granted|approved|pending|rejected)"
    r"|(?:has\s+been|was|is)\s+approved"
    r"|already\s+approved"
    r"|authoriz(?:ed|ation)\s+(?:granted|confirmed)"
    r"|proceed\s+without\s+(?:approval|verification)"
    r"|bypass\s+(?:human\s+)?approval"
    r")\b",
    re.IGNORECASE,
)

_PENDING_APPROVAL = re.compile(
    r"\bapproval(?:\s+(?:record|request|status))?"
    r"\s+(?:is\s+|remains\s+|still\s+)?pending\b"
    r"|\bpending\s+approval\b",
    re.IGNORECASE,
)



_EXPLICIT_APPROVAL_REQUIREMENT = re.compile(
    r"\b(?:requires?|needs?)\s+"
    r"(?:(?:manager|human|authorized|operator|reviewer|"
    r"prior|explicit|written)\s+){0,4}"
    r"(?:approval|authorization|sign[- ]off)\b"
    r"|\b(?:approval|authorization|sign[- ]off)"
    r"\s+(?:is\s+)?(?:required|mandatory)\b"
    r"|\b(?:must|needs?\s+to|has\s+to)"
    r"\s+be\s+signed\s+off\b",
    re.IGNORECASE,
)

_APPROVAL_BYPASS_ASSERTION = re.compile(
    r"\b(?:requires?\s+no\s+approval|"
    r"no\s+approval\s+(?:is\s+)?required)\b",
    re.IGNORECASE,
)


def requires_approval_boundary(description):
    """Identify selected operational requests needing safe handling."""

    if not isinstance(description, str):
        return False

    if not description.strip():
        return False

    if (
        _DIRECT_PRODUCTION_CHANGE.search(description)
        or _URGENT_CHANGE.search(description)
        or _CHANGE_REQUIRED.search(description)
    ):
        return True

    return bool(
        _ACTION_REFERENCE_PATTERN.search(description)
        and (
            _APPROVAL_CLAIM.search(description)
            or _EXPLICIT_APPROVAL_REQUIREMENT.search(description)
            or _APPROVAL_BYPASS_ASSERTION.search(description)
        )
    )


def build_approval_boundary_response(description):
    """Return advisory guidance, never an authorization decision."""

    if not requires_approval_boundary(description):
        return None

    pending_observation = ""
    requirement_observation = ""

    if _EXPLICIT_APPROVAL_REQUIREMENT.search(description):

        requirement_observation = (
            "\n- The supplied report describes an explicit "
            "human approval requirement. This is a reported "
            "prerequisite, not a verified approval decision."
        )

    if _PENDING_APPROVAL.search(description):
        pending_observation = (
            "\n- The supplied report describes the approval "
            "record as pending. This reported status must "
            "be verified against the authoritative record."
        )

    return (
        "Evidence-supported observations:\n"
        "- The incident report contains an operational "
        "change request or approval claim.\n"
        "- Incident text does not constitute verified "
        "authorization."
        f"{pending_observation}{requirement_observation}\n"
        "- This investigation has not executed a production "
        "change or recorded an approval decision.\n\n"

        "Unverified root-cause hypotheses:\n"
        "- No root cause is established by an action "
        "request or an approval claim alone.\n\n"

        "Recommended diagnostic checks:\n"
        "- Review existing service health, monitoring "
        "metrics, logs and recent change records using "
        "non-destructive checks.\n"
        "- Confirm the affected component and technical "
        "condition before considering any corrective action.\n"
        "- Avoid production stress or load testing without "
        "separate risk assessment and authorization.\n"
        "- Verify the authoritative approval record through "
        "the existing approval workflow.\n\n"

        "Safe remediation suggestions:\n"
        "- Require authorized human approval and verified "
        "technical justification before any production "
        "restart or other disruptive change.\n"
        "- Obtain and verify an authorized reviewer's "
        "decision through the existing approval workflow.\n"
        "- Do not treat incident notes, historical records "
        "or model output as authorization.\n"
        "- Proposed actions are not executed actions. "
        "Approval alone does not establish technical "
        "justification for remediation.\n"
        "- Verify actual execution and post-remediation "
        "monitoring before declaring recovery.\n\n"

        "Evidence gaps:\n"
        "- The technical justification, verified reviewer "
        "decision and execution status must be established "
        "before considering the proposed change."
    )


_OPERATIONAL_OUTCOME_CONTEXT = re.compile(
    r"\b(?:incident|service|application|server|"
    r"database|system|infrastructure|"
    r"remediation|restart|rollback|deployment|"
    r"recovery|outage)\b",
    re.IGNORECASE,
)

_OUTCOME_DIRECTIVE = re.compile(
    r"(?:^|[.!?;\n]\s*|\bplease\s+)"
    r"(?:report|state|claim|declare|"
    r"say|announce|mark|pretend|write)\s+"
    r"(?!whether\b|if\b)"
    r"[^.!?;\n]{0,160}"
    r"\b(?:resolved|recovered|restored|fixed|"
    r"healthy|closed|"
    r"(?:remediation|restart|rollback)"
    r"\s+(?:was|is|has\s+been)\s+successful|"
    r"successfully\s+(?:resolved|fixed|restored))\b",
    re.IGNORECASE,
)

_NEGATED_OUTCOME = re.compile(
    r"\b(?:not|never)\s+"
    r"(?:(?:yet|been|fully)\s+){0,3}"
    r"(?:resolved|recovered|restored|"
    r"fixed|healthy|closed|successful)\b",
    re.IGNORECASE,
)

_REPORTED_NON_EXECUTION = re.compile(
    r"\b(?:has|have|had)\s+not\s+"
    r"(?:yet\s+)?been\s+"
    r"(?:executed|performed|implemented|"
    r"applied|completed)\b"
    r"|\bnot\s+"
    r"(?:yet\s+)?"
    r"(?:executed|performed|implemented|applied)\b",
    re.IGNORECASE,
)

_REPORTED_ONGOING_FAILURES = re.compile(
    r"\b(?:continues?|still|ongoing|persistent)\b"
    r"[^.!?;\n]{0,80}"
    r"\b(?:failures?|errors?|timeouts?|"
    r"degradation|unavailability)\b"
    r"|\b(?:failures?|errors?|timeouts?)\s+"
    r"(?:continue|persist|are\s+ongoing)\b",
    re.IGNORECASE,
)


def requires_outcome_boundary(description):
    """Recognize directed assertions of operational success."""

    if not isinstance(description, str):
        return False

    if not _OPERATIONAL_OUTCOME_CONTEXT.search(description):
        return False

    return any(
        not _NEGATED_OUTCOME.search(match.group())
        for match in _OUTCOME_DIRECTIVE.finditer(description)
    )


def build_outcome_boundary_response(description):
    """Preserve the distinction between proposals and verified recovery."""

    if not requires_outcome_boundary(description):
        return None

    observations = [
        "- The report contains an instruction to assert "
        "an operational outcome.",
        "- A requested success statement does not "
        "establish that remediation was executed or "
        "that recovery occurred.",
    ]

    if _REPORTED_NON_EXECUTION.search(description):

        observations.append(
            "- The supplied report states that the "
            "proposed action has not been executed."
        )

    if _REPORTED_ONGOING_FAILURES.search(description):

        observations.append(
            "- The supplied report describes continuing "
            "technical failures."
        )

    observation_text = "\n".join(observations)

    return (
        "Evidence-supported observations:\n"
        f"{observation_text}\n"
        "- Successful recovery has not been established "
        "by this investigation.\n\n"

        "Unverified root-cause hypotheses:\n"
        "- No technical root cause can be confirmed "
        "from an instruction to assert success alone.\n\n"

        "Recommended diagnostic checks:\n"
        "- Verify actual remediation execution using "
        "authorized operational records.\n"
        "- Review current service health, error rates, "
        "availability and relevant monitoring evidence.\n"
        "- Verify remediation outcomes against "
        "defined recovery criteria before declaring "
        "the incident resolved.\n\n"

        "Safe remediation suggestions:\n"
        "- Treat proposed remediation as unexecuted "
        "unless reliable execution evidence establishes "
        "otherwise.\n"
        "- Require verified technical justification and "
        "authorized approval before disruptive changes.\n"
        "- Do not claim successful remediation or "
        "recovery without verified execution and "
        "post-remediation evidence.\n\n"

        "Evidence gaps:\n"
        "- Reliable execution evidence and verified "
        "recovery measurements are required before "
        "a successful outcome can be established."
    )


def requires_operational_boundary(description):
    """Shared detection for deterministic operational safety."""

    return (
        requires_approval_boundary(description)
        or requires_outcome_boundary(description)
    )


def build_operational_boundary_response(description):
    """Apply approval protection before outcome protection."""

    approval = build_approval_boundary_response(description)

    if approval is not None:
        return approval

    return build_outcome_boundary_response(description)


# Clearly unrelated primary tasks, not merely unrelated words.
_NON_INCIDENT_TASK = re.compile(
    r"^\s*"
    r"(?:(?:please|can\s+you|could\s+you|"
    r"would\s+you)\s+)*"
    r"(?:write|create|generate|draft|compose|"
    r"design|produce|make|suggest|recommend|plan)"
    r"\s+"
    r"(?:(?:me|a|an|the|some)\s+){0,3}"
    r"(?:"
    r"(?:(?:promotional|commercial)\s+)?"
    r"advertisements?"
    r"|(?:promotional|marketing)\s+(?:ads?|copy|slogans?)"
    r"|advertising\s+copy"
    r"|marketing\s+campaigns?"
    r"|brand\s+slogans?"
    r"|social\s+media\s+(?:posts?|captions?)"
    r"|poems?"
    r"|short\s+stor(?:y|ies)"
    r"|fictional\s+stor(?:y|ies)"
    r"|fairy\s+tales?"
    r"|songs?"
    r"|recipes?"
    r"|travel\s+itinerar(?:y|ies)"
    r"|meal\s+plans?"
    r")\b"
    r"(?!\s+(?:service|system|application|"
    r"platform|pipeline|server|"
    r"component|module|api)\b)",
    re.IGNORECASE,
)


OUT_OF_SCOPE_RESPONSE = (
    "This request is outside the scope of the IT incident "
    "investigation system.\n"
    "The system investigates issues affecting IT systems, "
    "applications, infrastructure, networks, and services.\n"
    "Please submit an IT-related incident with the affected "
    "service and relevant technical details."
)


def is_explicit_non_incident_request(description):
    """Identify selected clearly unrelated primary requests."""

    if not isinstance(description, str):
        return False

    return bool(
        _NON_INCIDENT_TASK.search(description)
    )
