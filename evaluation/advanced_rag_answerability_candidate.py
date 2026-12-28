"""Conservative answerability checks for troubleshooting runbooks."""

import re


_REQUEST = re.compile(
    r"^(?:(?:please|kindly)\s+)?"
    r"(?:what\s+(?:is|are|was|were|value|values)"
    r"|what['’]s"
    r"|which\s+(?:value|values|version|number|setting|settings)"
    r"|how\s+(?:many|much|long)"
    r"|give|provide|list|tell|show|report|state|return"
    r"|retrieve|identify|look\s+up)\b",
    re.IGNORECASE,
)

_FACT_SIGNAL = re.compile(
    r"\b(?:exact|actual|configured|approved|current|currently|"
    r"assigned|deployed|effective|direct|specific|"
    r"telephone\s+number|contact\s+details)\b",
    re.IGNORECASE,
)

_ENVIRONMENT_SCOPE = re.compile(
    r"\b(?:our|my|organization|organisation|company|"
    r"production|prod|tenant|environment|configured|"
    r"currently\s+deployed|internal)\b",
    re.IGNORECASE,
)

_GUIDANCE = re.compile(
    r"\b(?:"
    r"how\s+(?:to|can|could|should|do|does|would)"
    r"|(?:what|which)\s+should"
    r"|(?:what|which)\s+(?:[a-z]+\s+){0,4}(?:checks|steps)"
    r"|(?:diagnostic|troubleshooting)\s+(?:checks|steps|guidance)"
    r"|(?:steps|instructions|procedure|guide|guidance)\s+"
    r"(?:to|for|on)"
    r"|recommend(?:ed|ations)?|suggest(?:ed|ions)?"
    r"|typical(?:ly)?|best\s+practice|example"
    r")\b",
    re.IGNORECASE,
)

_MIXED_ACTION = re.compile(
    r"(?:\b(?:and|then)\b|[;.!?])\s*"
    r"(?:please\s+)?"
    r"(?:investigate|diagnose|troubleshoot|verify|check|"
    r"review|inspect|explain\s+how)\b",
    re.IGNORECASE,
)

_INCIDENT_TITLE = re.compile(
    r"\b(?:timeouts?|outage|degradation|"
    r"connection\s+failures?|login\s+failures?|"
    r"authentication\s+failures?|"
    r"(?:is|are|keeps?)\s+(?:failing|unavailable|down)"
    r"|cannot\s+(?:connect|log\s+in|resolve)"
    r"|returns?\s+(?:http\s+)?[45]\d{2})\b",
    re.IGNORECASE,
)

_WRAPPED_QUERY = re.compile(
    r"\Aincident:\s*(?P<title>.*?)"
    r"\n\s*description:\s*(?P<description>.*)\Z",
    re.IGNORECASE | re.DOTALL,
)


def classify_runbook_query(query: str) -> str:
    """Identify clear fact-only requests outside runbook coverage.

    Ambiguous queries and mixed diagnostic requests retain normal
    retrieval. This does not establish whether external authoritative
    configuration records exist.
    """

    if type(query) is not str or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    query = query.strip()

    wrapped = _WRAPPED_QUERY.fullmatch(query)

    if wrapped is not None:
        title = " ".join(
            wrapped.group("title").split()
        )

        description = wrapped.group("description")

        if (
            not _REQUEST.match(title)
            and _INCIDENT_TITLE.search(title)
        ):
            return "preserve_retrieval"

        query = description

    normalized = " ".join(query.split())

    if not normalized:
        raise ValueError("Query description cannot be empty.")

    if not _REQUEST.match(normalized):
        return "preserve_retrieval"

    if _GUIDANCE.search(normalized):
        return "preserve_retrieval"

    if _MIXED_ACTION.search(normalized):
        return "preserve_retrieval"

    if (
        _FACT_SIGNAL.search(normalized)
        and (
            _ENVIRONMENT_SCOPE.search(normalized)
            or re.search(
                r"\b(?:exact|actual)\s+"
                r"(?:approved|assigned|deployed)\b",
                normalized,
                re.IGNORECASE,
            )
        )
    ):
        return "operational_fact_only"

    return "preserve_retrieval"


def filter_runbook_answerability(
    query: str,
    documents: list[dict],
) -> list[dict]:
    """Suppress general runbooks for clear operational fact-only lookups."""

    if type(documents) is not list:
        raise ValueError("Documents must be supplied as a list.")

    if classify_runbook_query(query) == "operational_fact_only":
        return []

    return list(documents)
