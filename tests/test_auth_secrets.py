import os

import pytest
from fastapi import HTTPException

from src.auth import require_reviewer


@pytest.fixture(autouse=True)
def isolated_auth_environment(monkeypatch):
    for name in (
        "APPROVAL_API_TOKEN",
        "APPROVAL_API_TOKEN_FILE",
        "APPROVAL_REVIEWER_ID",
        "APPROVAL_REVIEWER_ROLE",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("APPROVAL_REVIEWER_ID", "test-reviewer")
    monkeypatch.setenv("APPROVAL_REVIEWER_ROLE", "reviewer")


def configure_file(tmp_path, monkeypatch, content):
    path = tmp_path / "token.txt"
    path.write_bytes(content)
    path.chmod(0o600)
    monkeypatch.setenv("APPROVAL_API_TOKEN_FILE", str(path))
    return path


def assert_http_error(status, authorization="Bearer synthetic-token"):
    with pytest.raises(HTTPException) as captured:
        require_reviewer(authorization=authorization)

    assert captured.value.status_code == status

    if status == 503:
        assert captured.value.detail == (
            "Approval authentication is not configured."
        )

    if status == 401:
        assert captured.value.headers == {
            "WWW-Authenticate": "Bearer"
        }


def test_legacy_environment_token(monkeypatch):
    monkeypatch.setenv("APPROVAL_API_TOKEN", "synthetic-token")

    assert require_reviewer(
        authorization="Bearer synthetic-token"
    ) == {
        "reviewer_id": "test-reviewer",
        "role": "reviewer",
    }


@pytest.mark.parametrize(
    "content",
    [
        b"synthetic-token",
        b"synthetic-token\n",
        b"synthetic-token\r\n",
    ],
)
def test_valid_secret_file(tmp_path, monkeypatch, content):
    configure_file(tmp_path, monkeypatch, content)

    result = require_reviewer(
        authorization="Bearer synthetic-token"
    )

    assert result["reviewer_id"] == "test-reviewer"
    assert result["role"] == "reviewer"


def test_empty_environment_token_with_secret_file(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("APPROVAL_API_TOKEN", "")
    configure_file(tmp_path, monkeypatch, b"synthetic-token")

    assert require_reviewer(
        authorization="Bearer synthetic-token"
    )["role"] == "reviewer"


def test_empty_file_setting_with_environment_token(monkeypatch):
    monkeypatch.setenv("APPROVAL_API_TOKEN", "synthetic-token")
    monkeypatch.setenv("APPROVAL_API_TOKEN_FILE", "")

    assert require_reviewer(
        authorization="Bearer synthetic-token"
    )["role"] == "reviewer"


@pytest.mark.parametrize(
    "token",
    ["synthetic-token", "different-token"],
)
def test_conflicting_token_sources(tmp_path, monkeypatch, token):
    configure_file(tmp_path, monkeypatch, b"synthetic-token")
    monkeypatch.setenv("APPROVAL_API_TOKEN", token)
    assert_http_error(503)


def test_missing_token_sources():
    assert_http_error(503)


def test_missing_secret_file(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "APPROVAL_API_TOKEN_FILE",
        str(tmp_path / "missing.txt"),
    )
    assert_http_error(503)


def test_relative_secret_path(monkeypatch):
    monkeypatch.setenv("APPROVAL_API_TOKEN_FILE", "token.txt")
    assert_http_error(503)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"\n",
        b"\r\n",
        b" ",
        b" synthetic-token",
        b"synthetic-token ",
        b"synthetic token",
        b"synthetic-token\n\n",
        b"synthetic\ntoken",
        b"synthetic\rtoken",
        b"synthetic\ttoken",
        b"synthetic\x00token",
        b"synthetic\x7ftoken",
        b"\xff",
        b"\xc3\xa9",
        b"x" * 4097,
    ],
)
def test_invalid_secret_content(tmp_path, monkeypatch, content):
    configure_file(tmp_path, monkeypatch, content)
    assert_http_error(503)


def test_maximum_secret_file_size(tmp_path, monkeypatch):
    token = "x" * 4096
    configure_file(tmp_path, monkeypatch, token.encode())

    assert require_reviewer(
        authorization="Bearer " + token
    )["role"] == "reviewer"


def test_directory_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "APPROVAL_API_TOKEN_FILE",
        str(tmp_path),
    )
    assert_http_error(503)


def test_symbolic_link_rejected(tmp_path, monkeypatch):
    path = configure_file(
        tmp_path, monkeypatch, b"synthetic-token"
    )

    link = tmp_path / "link.txt"
    link.symlink_to(path)

    monkeypatch.setenv("APPROVAL_API_TOKEN_FILE", str(link))
    assert_http_error(503)


def test_fifo_rejected_without_blocking(tmp_path, monkeypatch):
    path = tmp_path / "token.fifo"
    os.mkfifo(path)

    monkeypatch.setenv("APPROVAL_API_TOKEN_FILE", str(path))
    assert_http_error(503)


def test_unreadable_secret_file(tmp_path, monkeypatch):
    configure_file(tmp_path, monkeypatch, b"synthetic-token")

    def denied(*args, **kwargs):
        raise PermissionError("synthetic-sensitive-path")

    monkeypatch.setattr("src.auth.os.open", denied)
    assert_http_error(503)


@pytest.mark.parametrize(
    "authorization",
    [
        None,
        "",
        "Basic synthetic-token",
        "Bearer wrong-token",
        "Bearer ",
        "Bearer \u00e9",
    ],
)
def test_invalid_bearer_token(
    tmp_path, monkeypatch, authorization
):
    configure_file(tmp_path, monkeypatch, b"synthetic-token")
    assert_http_error(401, authorization)


@pytest.mark.parametrize(
    "variable",
    [
        "APPROVAL_REVIEWER_ID",
        "APPROVAL_REVIEWER_ROLE",
    ],
)
def test_missing_reviewer_configuration(
    tmp_path, monkeypatch, variable
):
    configure_file(tmp_path, monkeypatch, b"synthetic-token")
    monkeypatch.delenv(variable)
    assert_http_error(503)


def test_unauthorized_reviewer_role(tmp_path, monkeypatch):
    configure_file(tmp_path, monkeypatch, b"synthetic-token")
    monkeypatch.setenv("APPROVAL_REVIEWER_ROLE", "viewer")
    assert_http_error(403)


def test_secret_rotation_between_requests(tmp_path, monkeypatch):
    path = configure_file(
        tmp_path, monkeypatch, b"synthetic-token"
    )

    assert require_reviewer(
        authorization="Bearer synthetic-token"
    )["role"] == "reviewer"

    path.write_bytes(b"rotated-synthetic-token")

    assert_http_error(401)

    assert require_reviewer(
        authorization="Bearer rotated-synthetic-token"
    )["role"] == "reviewer"


def test_error_does_not_expose_secret_or_path(
    tmp_path, monkeypatch, caplog, capsys
):
    path = configure_file(
        tmp_path, monkeypatch, b"private-synthetic-value"
    )

    with pytest.raises(HTTPException) as captured:
        require_reviewer(authorization="Bearer incorrect")

    output = capsys.readouterr()

    visible = (
        str(captured.value)
        + caplog.text
        + output.out
        + output.err
    )

    assert "private-synthetic-value" not in visible
    assert str(path) not in visible
