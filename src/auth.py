
import hmac
import os
import stat

from fastapi import Header, HTTPException


_MAX_SECRET_FILE_BYTES = 4096


def _resolve_approval_token() -> str | None:
    """Resolve one configured token source without exposing secrets."""
    token = os.getenv("APPROVAL_API_TOKEN")
    secret_file = os.getenv("APPROVAL_API_TOKEN_FILE")

    if token and secret_file:
        return None

    if not secret_file:
        return token

    try:
        if not os.path.isabs(secret_file):
            return None

        flags = (
            os.O_RDONLY
            | os.O_NOFOLLOW
            | os.O_NONBLOCK
            | os.O_CLOEXEC
        )

        descriptor = os.open(secret_file, flags)

        try:
            metadata = os.fstat(descriptor)

            if not stat.S_ISREG(metadata.st_mode):
                return None

            if not 0 < metadata.st_size <= _MAX_SECRET_FILE_BYTES:
                return None

            with os.fdopen(
                descriptor, "rb", closefd=False
            ) as handle:
                raw = handle.read(_MAX_SECRET_FILE_BYTES + 1)

        finally:
            os.close(descriptor)

        if not 0 < len(raw) <= _MAX_SECRET_FILE_BYTES:
            return None

        if raw.endswith(b"\r\n"):
            raw = raw[:-2]
        elif raw.endswith(b"\n"):
            raw = raw[:-1]

        value = raw.decode("ascii")

        if not value:
            return None

        if any(not 33 <= ord(char) <= 126 for char in value):
            return None

        return value

    except (OSError, ValueError, AttributeError):
        return None


def require_reviewer(
    authorization: str | None = Header(default=None),
) -> dict[str, str]:
    """Authenticate a reviewer using a configured bearer token."""
    expected_token = _resolve_approval_token()
    reviewer_id = os.getenv("APPROVAL_REVIEWER_ID")
    reviewer_role = os.getenv("APPROVAL_REVIEWER_ROLE")

    if not expected_token or not reviewer_id or not reviewer_role:
        raise HTTPException(
            status_code=503,
            detail="Approval authentication is not configured.",
        )

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Bearer token required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    supplied_token = authorization.removeprefix("Bearer ")

    if not hmac.compare_digest(
        supplied_token.encode("utf-8"),
        expected_token.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if reviewer_role != "reviewer":
        raise HTTPException(
            status_code=403,
            detail="Reviewer role required.",
        )

    return {
        "reviewer_id": reviewer_id,
        "role": reviewer_role,
    }
