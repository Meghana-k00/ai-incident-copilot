"""Deterministic credential redaction for AI investigation data."""

import re
import json
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock


REDACTED = "[REDACTED]"


_LABEL = (
    r"(?:password|passwd|pwd|passphrase|"
    r"(?:api|access|refresh|auth|session)[ _-]*(?:key|token)|"
    r"client[ _-]*secret|private[ _-]*key|"
    r"credentials?|secret|token)"
)

_VALUE = (
    r'"(?:\\.|[^"\\\r\n])*"'
    r"|'(?:\\.|[^'\\\r\n])*'"
    r"|\[REDACTED\]"
    r"""|[^\s,;'"<>{}\[\]`]+"""
)

_PATTERNS = (
    re.compile(
        r"(?i)\bbearer[ \t]+"
        r"(?P<value>(?:"
        r"(?=[A-Za-z0-9._~+/-]*[0-9_~+/-])"
        r"[A-Za-z0-9._~+/-]+"
        r"|[A-Za-z]{16,}"
        r")={0,2})(?![A-Za-z0-9._~+/-])"
    ),
    re.compile(
        rf"(?i)(?<![A-Za-z0-9]){_LABEL}\b"
        rf"""["']?[ \t]*[:=][ \t]*"""
        rf"(?P<value>{_VALUE})"
    ),
    re.compile(
        rf"(?i)\b(?:authorization|proxy-authorization)"
        rf"""["']?[ \t]*[:=][ \t]*["']?"""
        rf"(?:bearer|basic)[ \t]+"
        rf"(?P<value>{_VALUE})"
    ),
    re.compile(
        r"://[^\s/:@]+:"
        r"(?P<value>[^@\s/]+)@"
    ),
    re.compile(
        r"(?P<value>"
        r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
        r"[\s\S]*?"
        r"-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----"
        r")"
    ),
    re.compile(
        r"\b(?P<value>"
        r"eyJ[A-Za-z0-9_-]+\."
        r"[A-Za-z0-9_-]+\."
        r"[A-Za-z0-9_-]+"
        r")\b"
    ),
)

_SENSITIVE_KEYS = frozenset({
    "password",
    "passwd",
    "pwd",
    "passphrase",
    "apikey",
    "apitoken",
    "accesstoken",
    "refreshtoken",
    "authtoken",
    "sessiontoken",
    "clientsecret",
    "privatekey",
    "credential",
    "credentials",
    "secret",
    "token",
    "authorization",
})


def _sensitive_key(key):
    normalized = re.sub(
        r"[^a-z0-9]",
        "",
        key.casefold(),
    )

    return normalized in _SENSITIVE_KEYS


class CredentialScopeError(RuntimeError):
    """Raised when a credential scope cannot safely authorize use."""


class CredentialProtector:
    """Keep discovered credential values within one protection scope.

    Do not persist, serialize or log this object.
    """

    def __init__(self):
        self._values = set()
        self._lock = RLock()
        self._closed = False
        self._closed_with_credentials = False

    def _remember(self, value):
        if not value:
            return

        if (
            len(value) >= 2
            and value[0] in ('"', "'")
            and value[-1] == value[0]
        ):
            value = value[1:-1]

        if not value or value == REDACTED:
            return

        self._values.add(value)

        # Also recognize an occurrence without trailing
        # sentence punctuation.
        trimmed = value.rstrip(".!?")

        if trimmed and trimmed != REDACTED:
            self._values.add(trimmed)

    def _discover_text(self, text):
        for pattern in _PATTERNS:
            for match in pattern.finditer(text):
                self._remember(match.group("value"))

    def _collect(self, value):
        if isinstance(value, str):
            self._discover_text(value)

        elif isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(
                        "Payload keys must be strings."
                    )

                if _sensitive_key(key) and isinstance(item, str):
                    self._remember(item)

                self._collect(item)

        elif isinstance(value, (list, tuple)):
            for item in value:
                self._collect(item)

        elif value is not None and type(value) not in (
            bool, int, float
        ):
            raise TypeError(
                "Unsupported credential protection payload type."
            )

    def _replacement_pattern(self):
        values = sorted(
            self._values,
            key=lambda value: (-len(value), value),
        )

        alternatives = sorted(
            set(values) | {REDACTED},
            key=lambda value: (-len(value), value),
        )

        return re.compile(
            "|".join(
                re.escape(value)
                for value in alternatives
            )
        )

    def _rewrite(self, value, pattern):
        if isinstance(value, str):
            return pattern.sub(REDACTED, value)

        if isinstance(value, dict):
            return {
                key: (
                    REDACTED
                    if (
                        _sensitive_key(key)
                        and isinstance(item, str)
                        and item
                    )
                    else self._rewrite(item, pattern)
                )
                for key, item in value.items()
            }

        if isinstance(value, list):
            return [
                self._rewrite(item, pattern)
                for item in value
            ]

        if isinstance(value, tuple):
            return tuple(
                self._rewrite(item, pattern)
                for item in value
            )

        return value

    def redact_text(self, text):
        """Discover and replace sensitive text."""

        with self._lock:
            self._ensure_open()

            if not isinstance(text, str):
                raise TypeError("Text must be a string.")

            self._discover_text(text)

            return self._rewrite(
                text,
                self._replacement_pattern(),
            )

    def redact_payload(self, payload):
        """Return a sanitized copy of JSON-shaped data.

        Dictionary keys are assumed to be trusted schema fields.
        """

        with self._lock:
            self._ensure_open()

            self._collect(payload)

            return self._rewrite(
                payload,
                self._replacement_pattern(),
            )



    def _ensure_open(self):
        if self._closed:
            raise CredentialScopeError(
                "Credential protection scope is closed."
            )

    def redact_known_text(self, text):
        """Replace previously discovered credential values."""

        if not isinstance(text, str):
            raise TypeError("Text must be a string.")

        with self._lock:
            self._ensure_open()

            return self._rewrite(
                text,
                self._replacement_pattern(),
            )

    def close(self):
        """Clear credential values after investigation."""

        with self._lock:

            if self._closed:
                return

            self._closed_with_credentials = bool(
                self._values
            )

            self._values.clear()
            self._closed = True

    def scope_status(self):
        """Return lifecycle metadata without retaining credentials."""

        with self._lock:
            return (
                self._closed,
                self._closed_with_credentials,
            )



    def remember_value(self, value):
        """Register a credential identified by a trusted matcher."""

        if not isinstance(value, str):
            raise TypeError(
                "Credential value must be a string."
            )

        with self._lock:
            self._ensure_open()
            self._remember(value)


def redact_sensitive_text(text):
    """Redact credentials using an independent protection scope."""

    return CredentialProtector().redact_text(text)


_active_credential_scope = ContextVar(
    "active_credential_scope",
    default=None,
)


def active_credential_protector():
    """Retrieve the current investigation protector."""

    return _active_credential_scope.get()


@contextmanager
def credential_protection_scope(*, reuse_existing=False):
    """Create an isolated investigation credential scope."""

    existing = active_credential_protector()

    if (
        reuse_existing
        and existing is not None
        and not existing.scope_status()[0]
    ):
        yield existing
        return

    protector = CredentialProtector()

    token = _active_credential_scope.set(
        protector
    )

    try:
        yield protector

    finally:
        try:
            protector.close()
        finally:
            _active_credential_scope.reset(token)


def protect_structured_answer(answer, protector):
    """Protect structured output before schema validation."""

    if (
        protector is None
        or not isinstance(answer, str)
        or not answer.strip()
    ):
        return answer

    try:
        parsed = json.loads(answer)

    except (ValueError, RecursionError):

        sanitized = protector.redact_text(answer)

        if sanitized != answer:
            return "INVALID_STRUCTURED_JSON"

        return answer

    protected = protector.redact_payload(parsed)

    def contains_known_key(value):

        if isinstance(value, dict):
            return any(
                protector.redact_known_text(key) != key
                or contains_known_key(item)
                for key, item in value.items()
            )

        if isinstance(value, list):
            return any(
                contains_known_key(item)
                for item in value
            )

        return False

    if contains_known_key(protected):
        return "INVALID_STRUCTURED_JSON"

    if protected == parsed:
        candidate = answer
    else:
        candidate = json.dumps(
            protected,
            ensure_ascii=True,
        )

    if protector.redact_known_text(candidate) != candidate:
        return "INVALID_STRUCTURED_JSON"

    return candidate


@contextmanager
def structured_credential_replay_scope(prompt):
    """Handle retained execution contexts without reusing closed secrets."""

    existing = active_credential_protector()

    if existing is None:
        yield
        return

    closed, had_credentials = existing.scope_status()

    if not closed:
        yield
        return

    # Never reactivate a completed credential-bearing scope.
    if had_credentials:
        raise CredentialScopeError(
            "Expired credential-bearing scope cannot be replayed."
        )

    # A retained credential-free context may perform ordinary
    # generation using a new, isolated protection scope.
    with credential_protection_scope() as fresh:

        if isinstance(prompt, str) and prompt.strip():

            if fresh.redact_text(prompt) != prompt:
                raise CredentialScopeError(
                    "Credential detected in a replay prompt."
                )

        yield


def current_or_new_protector():
    """Reuse the active investigation protection boundary."""

    existing = active_credential_protector()

    if existing is not None:
        return existing

    return CredentialProtector()


def protect_external_payload(payload, protector):
    """Protect external response values and reject unsafe field names."""

    protected = protector.redact_payload(payload)

    def validate_keys(value):

        if isinstance(value, dict):

            for key, item in value.items():

                if protector.redact_text(key) != key:
                    raise ValueError(
                        "Unsafe response field name."
                    )

                validate_keys(item)

        elif isinstance(value, (list, tuple)):

            for item in value:
                validate_keys(item)

    validate_keys(protected)

    return protected
