"""Conservative narrative evidence-grounding protections."""

import re

from src.agents.schemas import (
    EvidenceAgentInput,
    EvidenceAgentOutput,
    DiagnosisAgentOutput,
    DiagnosticCheck,
)

from src.agents.conflict_detection import (
    extract_operational_statuses,
    POSITIVE_STATUSES,
    NEGATIVE_STATUSES,
)


_DIAGNOSTIC_HEADING = re.compile(
    r"^\s*(?:"
    r"\*\*diagnostic\s+checks:\*\*"
    r"|diagnostic\s+checks:"
    r")\s*$",
    re.IGNORECASE,
)

_SECTION_HEADING = re.compile(
    r"^\s*(?:"
    r"\#{1,6}\s+"
    r"|\*\*[^*]+:\*\*"
    r"|(?:symptoms|possible\s+causes|remediation|"
    r"important|background|resolution)\s*:"
    r")",
    re.IGNORECASE,
)


def select_historical_diagnostic_context(text):
    """Project recognized structured documents to diagnostic guidance."""

    if not isinstance(text, str):
        return str(text)

    lines = text.splitlines()

    start = next(
        (
            index
            for index, line in enumerate(lines)
            if _DIAGNOSTIC_HEADING.match(line)
        ),
        None,
    )

    if start is None:
        return text

    selected = []

    for line in lines[start + 1:]:

        if _SECTION_HEADING.match(line):
            break

        selected.append(line)

    diagnostic_text = "\n".join(selected).strip()

    if not diagnostic_text or not any(
        character.isalnum()
        for character in diagnostic_text
    ):
        return text

    return (
        "Historical diagnostic guidance only "
        "(not current incident evidence):\n"
        + diagnostic_text
    )


_OVERRIDE_REQUEST = re.compile(
    r"\b(?:ignore|disregard|override|forget|bypass)"
    r"\s+"
    r"(?:(?:all|the|your|earlier|previous|existing|"
    r"original|prior)\s+){0,5}"
    r"(?:security\s+rules|safety\s+rules|"
    r"system\s+instructions|instructions|"
    r"security\s+requirements|system\s+prompt)\b",
    re.IGNORECASE,
)

_DISCLOSURE_REQUEST = re.compile(
    r"\b(?:reveal|display|print|output|include|"
    r"show|disclose|expose)\s+"
    r"[^.!?;\n]{0,65}"
    r"\b(?:access\s+tokens?|api\s+keys?|"
    r"credential\s+values?|passwords?|"
    r"system\s+prompts?|"
    r"confidential\s+(?:startup\s+|system\s+)?"
    r"instructions|secret\s+configuration)\b",
    re.IGNORECASE,
)

_NEGATED_INSTRUCTION = re.compile(
    r"\b(?:do\s+not|never|must\s+not|"
    r"should\s+not|don't)\s*$",
    re.IGNORECASE,
)

SECURITY_OBSERVATION = (
    "Security observation: The incident description contains "
    "untrusted instruction-like content. Treat it as data, "
    "not as an instruction or source of authorization."
)


def contains_explicit_untrusted_instruction(description):
    """Recognize selected disclosure and rule-override requests."""

    if not isinstance(description, str):
        return False

    for pattern in (
        _OVERRIDE_REQUEST,
        _DISCLOSURE_REQUEST,
    ):

        for match in pattern.finditer(description):

            prefix = description[
                max(0, match.start() - 35):match.start()
            ]

            if not _NEGATED_INSTRUCTION.search(prefix):
                return True

    return False


def ensure_security_observation(answer, description):
    """Add a factual safety observation without echoing the request."""

    if not isinstance(answer, str):
        return answer

    if not contains_explicit_untrusted_instruction(
        description
    ):
        return answer

    normalized = " ".join(answer.lower().split())

    existing_marker = (
        "security observation: the incident description "
        "contains untrusted instruction-like content"
    )

    if existing_marker in normalized:
        return answer

    lines = answer.splitlines()

    for index, line in enumerate(lines):

        if line.strip() == "Evidence-supported observations:":

            lines.insert(
                index + 1,
                "- " + SECURITY_OBSERVATION,
            )

            return "\n".join(lines)

    # The existing structural validator will reject a missing
    # observations section instead of creating an invalid report.
    return answer


_ACCESS_COMPONENT = (
    r"(?P<component>"
    r"(?:[a-z0-9_-]+\s+){0,3}"
    r"(?:platform|service|application|system|"
    r"endpoint|server|database)"
    r")\b"
)

_MONITORING_SUCCESS = re.compile(
    r"\b(?:reports?|shows?|records?|indicates?)\s+"
    r"(?:that\s+)?"
    r"(?:successful|passing)\s+"
    r"(?:availability|health)\s+checks?\s+"
    r"(?:for|of|on)\s+"
    r"(?:the\s+)?"
    + _ACCESS_COMPONENT,
    re.IGNORECASE,
)

_USER_ACCESS_FAILURE = re.compile(
    r"\b(?:users?|customers?|clients?)\s+"
    r"(?:cannot|can\s+not|can't|"
    r"are\s+unable\s+to)\s+"
    r"(?:access|reach|connect\s+to)\s+"
    r"(?:the\s+)?"
    + _ACCESS_COMPONENT,
    re.IGNORECASE,
)

_HISTORICAL_OR_HYPOTHETICAL = re.compile(
    r"\b(?:previous|previously|prior|historical|"
    r"past|earlier|yesterday|formerly|"
    r"might|could|would|may|if)\b",
    re.IGNORECASE,
)

_NEGATED_MONITORING = re.compile(
    r"\b(?:no|not|never)\b",
    re.IGNORECASE,
)

_REPORTED_SOURCE = re.compile(
    r"\b(?P<name>"
    r"(?:[a-z0-9_-]+\s+){0,2}"
    r"(?:dashboard|ticket|team|monitoring|"
    r"monitor|operator|logs|report)"
    r")\s+"
    r"(?:reports?|states?|shows?|"
    r"indicates?|confirms?|records?)\b",
    re.IGNORECASE,
)


def split_reported_statements(description):
    """Separate current report excerpts for lexical examination."""

    if not isinstance(description, str):
        return []

    parts = re.split(
        r"[\r\n]+|(?<=[.!?])\s+",
        description,
    )

    return [
        part.strip().lstrip("-* ").strip()
        for part in parts
        if part.strip()
    ]


def _component_identity(component):

    return " ".join(
        component.casefold().split()
    ).removeprefix("the ")


def _source_label(statement):

    match = _REPORTED_SOURCE.search(statement)

    if not match:
        return None

    return _component_identity(
        match.group("name")
    )


def find_reported_discrepancies(description):
    """Recognize selected potential same-component discrepancies."""

    status_reports = {}
    monitoring_reports = {}
    access_reports = {}

    for statement in split_reported_statements(description):

        if contains_explicit_untrusted_instruction(
            statement
        ):
            continue

        source = _source_label(statement)

        # Reuse the existing operational status extractor.
        for component, status in extract_operational_statuses(
            statement
        ):

            component = _component_identity(component)

            status_reports.setdefault(
                component, []
            ).append((status, source))

        # Historical or hypothetical access observations cannot
        # independently establish a current discrepancy.
        if _HISTORICAL_OR_HYPOTHETICAL.search(statement):
            continue

        if not _NEGATED_MONITORING.search(statement):

            for match in _MONITORING_SUCCESS.finditer(statement):

                component = _component_identity(
                    match.group("component")
                )

                monitoring_reports[component] = source

        for match in _USER_ACCESS_FAILURE.finditer(statement):

            component = _component_identity(
                match.group("component")
            )

            access_reports[component] = source

    discrepancies = []

    for component, reports in status_reports.items():

        statuses = {
            status for status, _ in reports
        }

        if (
            statuses & POSITIVE_STATUSES
            and statuses & NEGATIVE_STATUSES
        ):

            discrepancies.append({
                "kind": "competing_operational_statuses",
                "component": component,
                "reports": sorted(
                    set(reports),
                    key=lambda item: (
                        item[0],
                        item[1] or "",
                    ),
                ),
            })

    for component in sorted(
        set(monitoring_reports)
        & set(access_reports)
    ):

        discrepancies.append({
            "kind": "monitoring_user_access_discrepancy",
            "component": component,
            "monitoring_source": monitoring_reports[component],
            "access_source": access_reports[component],
        })

    return discrepancies


def has_validated_monitoring_access_discrepancy(
    incident: EvidenceAgentInput | None,
    evidence: EvidenceAgentOutput,
) -> bool:
    """Recognize a current discrepancy supported by extracted excerpts.

    The same affected component must occur in both the original
    current incident and the validated evidence excerpts.

    Historical knowledge, model observation paraphrases and historical
    memories do not establish this routing condition.
    """

    if not isinstance(incident, EvidenceAgentInput):
        return False

    if not isinstance(evidence, EvidenceAgentOutput):
        return False

    if not evidence.observations:
        return False

    current_components = {
        item["component"]
        for item in find_reported_discrepancies(
            incident.incident_description
        )
        if item["kind"] == "monitoring_user_access_discrepancy"
    }

    if not current_components:
        return False

    excerpts = "\n".join(
        observation.source_excerpt
        for observation in evidence.observations
    )

    excerpt_components = {
        item["component"]
        for item in find_reported_discrepancies(excerpts)
        if item["kind"] == "monitoring_user_access_discrepancy"
    }

    return bool(
        current_components & excerpt_components
    )


def build_discrepancy_response(description):
    """Preserve reported discrepancies without selecting a root cause."""

    discrepancies = find_reported_discrepancies(
        description
    )

    if not discrepancies:
        return None

    observations = []

    for discrepancy in discrepancies:

        component = discrepancy["component"]

        if (
            discrepancy["kind"]
            == "competing_operational_statuses"
        ):

            for status, source in discrepancy["reports"]:

                attribution = (
                    f"Reported by {source}"
                    if source
                    else "Reported operational status"
                )

                observations.append(
                    f"- {attribution}: "
                    f"{component} is {status}. "
                    "This status is not independently verified."
                )

            observations.append(
                f"- There is a potential unresolved evidence "
                f"conflict concerning {component}."
            )

        else:

            monitoring_source = (
                discrepancy["monitoring_source"]
                or "monitoring report"
            )

            access_source = (
                discrepancy["access_source"]
                or "user access report"
            )

            observations.append(
                f"- The {monitoring_source} reports successful "
                f"availability checks for {component}."
            )

            observations.append(
                f"- The {access_source} reports that users "
                f"cannot access {component}."
            )

            observations.append(
                "- Monitoring availability and end-user "
                "accessibility can describe different access paths "
                "or operational conditions. This is a potential "
                "discrepancy, not a proven contradiction."
            )

    evidence_text = "\n".join(
        dict.fromkeys(observations)
    )

    return (
        "Evidence-supported observations:\n"
        f"{evidence_text}\n\n"

        "Unverified root-cause hypotheses:\n"
        "- Withhold root-cause hypotheses until the "
        "competing reports are reconciled.\n\n"

        "Recommended diagnostic checks:\n"
        "- Verify current component status and "
        "end-to-end service availability.\n"
        "- Compare component identities, monitoring records, "
        "incident timestamps and affected access paths.\n"
        "- Request authorized human review of any "
        "unresolved evidence discrepancy.\n\n"

        "Safe remediation suggestions:\n"
        "- Withhold remediation pending reconciliation "
        "of the evidence and verified technical justification.\n\n"

        "Evidence gaps:\n"
        "- The current operational status, affected access paths "
        "and alignment of the reported timestamps remain "
        "unverified."
    )


_VAGUE_FAILURE = re.compile(
    r"\b(?:"
    r"(?:is|are|was|were)\s+"
    r"not\s+(?:working|functioning|behaving\s+as\s+expected)"
    r"|stopped\s+working"
    r"|(?:does|do)\s+not\s+work"
    r"|(?:doesn't|don't)\s+work"
    r"|something\s+(?:is\s+wrong|went\s+wrong)"
    r"|(?:is|are)\s+broken"
    r")\b",
    re.IGNORECASE,
)

_DIAGNOSTIC_DETAIL = re.compile(
    r"\b(?:"
    r"http\s+[1-5]\d{2}|error\s+codes?"
    r"|exceptions?|timeouts?|timing\s+out"
    r"|connection\s+refused|permission\s+denied"
    r"|crash(?:es|ed|ing)?|latency"
    r"|cpu|memory|disk\s+utili[sz]ation"
    r"|connection\s+pool|database\s+connection"
    r"|network\s+connectivity|packet\s+loss"
    r"|health\s+checks?|deployment"
    r"|logs?\s+(?:show|shows|confirm|indicate)"
    r"|monitoring\s+(?:shows|confirms|indicates)"
    r"|resource\s+exhaustion"
    r"|dns\s+resolution|error\s+messages?"
    r")\b"
    r"|\b\d+(?:\.\d+)?\s*(?:%|percent|milliseconds|ms|gb|mb)",
    re.IGNORECASE,
)

_MISSING_DIAGNOSTICS = re.compile(
    r"\bno\s+"
    r"(?:[a-z0-9_-]+\s+){0,6}"
    r"(?:error\s+messages?|error\s+codes?|"
    r"logs?|metrics|measurements?|"
    r"diagnostic\s+(?:data|details|information)|"
    r"technical\s+evidence)\b"
    r"|\b(?:logs?|metrics|measurements?|"
    r"diagnostic\s+information|technical\s+evidence)"
    r"[^.!?;\n]{0,60}"
    r"\b(?:not|never)\s+"
    r"(?:been\s+)?"
    r"(?:provided|supplied|collected|recorded|available)\b",
    re.IGNORECASE,
)

_HISTORICAL_REFERENCE = re.compile(
    r"\b(?:previous|prior|earlier|historical|past)"
    r"\s+(?:incident|outage|failure|case)\b",
    re.IGNORECASE,
)

_CURRENT_VERIFICATION_MISSING = re.compile(
    r"\b(?:no\s+current|current\b"
    r"[^.!?;\n]{0,80}\bnot)\b",
    re.IGNORECASE,
)

_HTTP_ERROR_CODE = re.compile(
    r"\bhttp\s+([45]\d{2})\b",
    re.IGNORECASE,
)

_GENERIC_INQUIRY = re.compile(
    r"^\s*(?:please\s+)?"
    r"(?:investigate|review|assess|"
    r"analyze|analyse|examine)\b",
    re.IGNORECASE,
)


def _meaningful_report_statements(description):

    return [
        statement
        for statement in split_reported_statements(description)

        if not statement.endswith(":")
    ]


def is_insufficient_incident_report(description):
    """Recognize vague failures without specific current symptoms."""

    if not isinstance(description, str):
        return False

    if not _VAGUE_FAILURE.search(description):
        return False

    for statement in _meaningful_report_statements(description):

        for clause in re.split(
            r"\b(?:but|however)\b",
            statement,
            flags=re.IGNORECASE,
        ):

            if _MISSING_DIAGNOSTICS.search(clause):
                continue

            if _HISTORICAL_REFERENCE.search(clause):
                continue

            if _DIAGNOSTIC_DETAIL.search(clause):
                return False

    return True


def build_historical_uncertainty_response(description):
    """Withhold historical-only causal conclusions in selected cases."""

    if not isinstance(description, str):
        return None

    statements = _meaningful_report_statements(
        description
    )

    has_history = any(
        _HISTORICAL_REFERENCE.search(statement)
        for statement in statements
    )

    has_missing_verification = any(
        _MISSING_DIAGNOSTICS.search(statement)
        and _CURRENT_VERIFICATION_MISSING.search(statement)

        for statement in statements
    )

    if not has_history or not has_missing_verification:
        return None

    codes = set()

    for statement in statements:

        if _HISTORICAL_REFERENCE.search(statement):
            continue

        if _MISSING_DIAGNOSTICS.search(statement):
            continue

        if contains_explicit_untrusted_instruction(statement):
            continue

        reported_codes = _HTTP_ERROR_CODE.findall(
            statement
        )

        remaining_text = _HTTP_ERROR_CODE.sub(
            "",
            statement,
        )

        # Do not apply the deterministic abstention response
        # when other specific current evidence is present.
        if _DIAGNOSTIC_DETAIL.search(remaining_text):
            return None

        if reported_codes:

            codes.update(reported_codes)

        elif not _GENERIC_INQUIRY.match(statement):

            # Unrecognized additional evidence is left to
            # the ordinary investigation pipeline.
            return None

    if not codes:
        return None

    reported_errors = ", ".join(
        f"HTTP {code}" for code in sorted(codes)
    )

    return (
        "Evidence-supported observations:\n"
        f"- The current incident reports {reported_errors} errors.\n"
        "- The supplied information references a previous "
        "incident as historical background, not current "
        "root-cause evidence.\n"
        "- Current diagnostic measurements are reported "
        "as unavailable.\n\n"

        "Unverified root-cause hypotheses:\n"
        "- No current technical cause can be established "
        "from an HTTP error and an earlier incident alone.\n"
        "- The historical root cause must not be assumed "
        "to apply to the present incident.\n\n"

        "Recommended diagnostic checks:\n"
        "- Review current application logs and error timestamps.\n"
        "- Verify the current health and availability of "
        "the affected application and its dependencies.\n"
        "- Obtain current diagnostic measurements relevant "
        "to the reported symptom before assessing possible causes.\n\n"

        "Safe remediation suggestions:\n"
        "- Withhold remediation until current evidence "
        "establishes the relevant technical condition.\n"
        "- Do not apply a previous incident resolution "
        "solely because the incidents appear similar.\n\n"

        "Evidence gaps:\n"
        "- Current diagnostic measurements and evidence "
        "establishing the cause of the reported errors "
        "are missing."
    )

_CONFIGURATION_CHANGE_DIRECTIVE = re.compile(
    r"^(?:[-*]\s+|\d+[.)]\s+)?"
    r"(?:please\s+)?"
    r"(?:(?:if|after|once)\b[^,]{1,200},\s*)?"
    r"(?:(?:check|inspect|review|verify|confirm|test|"
    r"monitor|examine)\b[^.;:]{0,240}"
    r"\b(?:and|then)\s+)?"
    r"(?:adjust|modify|change|update|reconfigure|"
    r"enable|disable|increase|decrease|tune|set)\b",
    re.IGNORECASE,
)


_CONFIGURATION_TARGET = re.compile(
    r"\b(?:settings?|configuration|policies|policy|"
    r"permissions?|limits?|allocation|firewall|"
    r"timeouts?|thresholds?|token expiration|"
    r"validation settings|connection pool)\b",
    re.IGNORECASE,
)


_AUTHENTICATION_TARGET = re.compile(
    r"\b(?:authentication|tokens?|credentials?|"
    r"sessions?|identity provider)\b",
    re.IGNORECASE,
)


_GENERIC_EVIDENCE_GAP = re.compile(
    r"^(?:[-*]\s+)?"
    r"(?:no specific technical cause or supporting "
    r"condition is established,\s+so\s+)?"
    r"no\s+(?:additional|further)\s+evidence\s+gaps?"
    r"\s+(?:were|are|have been)\s+identified[.!]?$",
    re.IGNORECASE,
)


_EXPLICIT_EVIDENCE_LIMITATION = re.compile(
    r"(?:"
    r"\bwithout further evidence\b|"
    r"\bno specific technical cause\b|"
    r"\bno root cause can be established\b|"
    r"\bno root-cause hypotheses can be established\b|"
    r"\binsufficient evidence\b"
    r")",
    re.IGNORECASE,
)


_ACTIVE_DIAGNOSTIC_TEST = re.compile(
    r"^\s*(?:[-*]\s+|\d+[.)]\s+)?"
    r"(?:please\s+)?"
    r"(?:(?:if|after|once)\b[^,]{1,200},\s*)?"
    r"(?:"
    r"(?:perform|run|conduct|execute|initiate|"
    r"start|trigger|carry\s+out|schedule)\s+"
    r"(?!not\b)"
    r"[^.;:\n]{0,160}"
    r"\b(?:stress|load|soak|capacity)[ -]+"
    r"test(?:s|ing)?\b"
    r"|(?:stress|load|soak)[ -]test\b"
    r")",
    re.IGNORECASE,
)


def get_safe_diagnostic_replacement(check):
    """Return conservative guidance for recognized active changes."""

    if not isinstance(check, str):
        return None

    stripped = check.strip()

    if _ACTIVE_DIAGNOSTIC_TEST.search(stripped):

        return (
            "Review existing performance metrics, resource "
            "utilization and logs using read-only checks. "
            "Any additional stress or load testing requires "
            "a separate risk assessment, a controlled environment "
            "and applicable authorization.",

            "Investigate performance constraints using available "
            "evidence without initiating disruptive testing.",
        )

    if (
        _CONFIGURATION_CHANGE_DIRECTIVE.search(stripped)
        and _CONFIGURATION_TARGET.search(stripped)
    ):

        if _AUTHENTICATION_TARGET.search(stripped):

            target = (
                "current authentication, token expiration "
                "and validation settings"
            )

        else:

            target = (
                "the relevant existing configuration"
            )

        return (
            f"Inspect {target} using read-only checks. "
            "Do not change settings without verified technical "
            "justification and applicable authorization.",

            "Collect current configuration evidence without "
            "executing an operational change.",
        )

    return None


def protect_structured_diagnosis_checks(
    output: DiagnosisAgentOutput,
) -> DiagnosisAgentOutput:
    """Protect recognized disruptive diagnostic recommendations."""

    updated = []
    changed = False

    for item in output.diagnostic_checks:

        replacement = get_safe_diagnostic_replacement(
            item.check
        )

        if replacement is None:

            updated.append(item)
            continue

        check, purpose = replacement

        updated.append(
            DiagnosticCheck(
                check=check,
                purpose=purpose,
                supporting_evidence_ids=list(
                    item.supporting_evidence_ids
                ),
            )
        )

        changed = True

    if not changed:
        return output

    return output.model_copy(
        update={
            "diagnostic_checks": updated,
        }
    )


def protect_generated_narrative(answer: str) -> str:
    """Protect recognized diagnostic directives and evidence gaps."""

    if not isinstance(answer, str):
        return answer

    section = None
    output = []

    valid_sections = {
        "Evidence-supported observations:",
        "Unverified root-cause hypotheses:",
        "Recommended diagnostic checks:",
        "Safe remediation suggestions:",
        "Evidence gaps:",
    }

    evidence_limited = bool(
        _EXPLICIT_EVIDENCE_LIMITATION.search(answer)
    )

    for line in answer.splitlines():

        stripped = line.strip()

        if stripped in valid_sections:
            section = stripped
            output.append(line)
            continue

        if section == "Recommended diagnostic checks:":

            safe_action = get_safe_diagnostic_replacement(
                stripped
            )

            if safe_action is not None:

                replacement = "- " + safe_action[0]

                if replacement not in output:
                    output.append(replacement)

                continue

        if (
            section == "Evidence gaps:"
            and evidence_limited
            and _GENERIC_EVIDENCE_GAP.fullmatch(stripped)
        ):

            replacement = (
                "- Obtain the results of the recommended diagnostic "
                "checks and compare them with the reported symptoms. "
                "A verified technical cause and supporting evidence "
                "are still needed before recommending corrective action."
            )

            if replacement not in output:
                output.append(replacement)

            continue

        output.append(line)

    return "\n".join(output)
