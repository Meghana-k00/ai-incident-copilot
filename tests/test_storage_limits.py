"""SQLite and REST pagination resource protection."""

import inspect
import sqlite3
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src import database, main


@pytest.fixture
def pending_database(monkeypatch):
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row

    connection.execute("""
        CREATE TABLE approval_requests (
            id INTEGER PRIMARY KEY,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    connection.executemany(
        """
        INSERT INTO approval_requests
            (id, status, created_at)
        VALUES (?, ?, ?)
        """,
        [
            (
                index,
                "pending" if index <= 125 else "approved",
                "2026-12-21T00:00:00",
            )
            for index in range(1, 131)
        ],
    )

    connection.commit()

    function_source = inspect.getsource(
        database.list_pending_approvals_page
    )

    import ast

    tree = ast.parse(function_source)

    candidates = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and "connection" in node.func.id.lower()
        and hasattr(database, node.func.id)
    ]

    assert len(set(candidates)) == 1, (
        "Database connection helper requires inspection"
    )

    helper = candidates[0]

    class ConnectionProxy:
        def execute(self, *args, **kwargs):
            return connection.execute(*args, **kwargs)

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        database,
        helper,
        lambda *args, **kwargs: ConnectionProxy(),
    )

    try:
        yield connection
    finally:
        connection.close()


def test_pending_default_page(pending_database):
    records = database.list_pending_approvals_page()

    assert len(records) == 20
    assert [row["id"] for row in records] == list(
        range(1, 21)
    )


def test_pending_maximum_page(pending_database):
    records = database.list_pending_approvals_page(
        limit=100
    )

    assert len(records) == 100


def test_pending_complete_record_access(pending_database):
    records = []

    for offset in range(0, 140, 20):
        records.extend(
            database.list_pending_approvals_page(
                limit=20,
                offset=offset,
            )
        )

    ids = [row["id"] for row in records]

    assert ids == list(range(1, 126))
    assert len(set(ids)) == 125


def test_pending_final_partial_page(pending_database):
    records = database.list_pending_approvals_page(
        limit=20,
        offset=120,
    )

    assert len(records) == 5


def test_pending_empty_page(pending_database):
    assert database.list_pending_approvals_page(
        offset=125
    ) == []


def test_pending_status_filter(pending_database):
    records = database.list_pending_approvals_page(
        limit=100,
        offset=100,
    )

    assert len(records) == 25

    assert all(
        row["status"] == "pending"
        for row in records
    )


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101, True, 1.5, "20"],
)
def test_invalid_database_limit(limit):
    with pytest.raises(ValueError):
        database.list_pending_approvals_page(
            limit=limit
        )


@pytest.mark.parametrize(
    "offset",
    [-1, 1000001, True, 1.5, "0"],
)
def test_invalid_database_offset(offset):
    with pytest.raises(ValueError):
        database.list_pending_approvals_page(
            offset=offset
        )


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def approval_path():
    routes = [
        route.path
        for route in main.app.routes
        if getattr(
            getattr(route, "endpoint", None),
            "__name__",
            "",
        ) == "read_pending_approvals"
    ]

    assert len(routes) == 1

    return routes[0]


@pytest.fixture
def reviewer_override():
    original = dict(main.app.dependency_overrides)

    main.app.dependency_overrides[
        main.require_reviewer
    ] = lambda: {
        "reviewer_id": "pagination-test",
        "role": "reviewer",
    }

    try:
        yield
    finally:
        main.app.dependency_overrides.clear()
        main.app.dependency_overrides.update(original)


def test_rest_incident_default_page(client, monkeypatch):
    query = Mock(return_value=[])

    monkeypatch.setattr(
        database,
        "get_incidents_page",
        query,
    )

    response = client.get("/incidents")

    assert response.status_code == 200
    assert response.json() == []

    query.assert_called_once_with(
        limit=20,
        offset=0,
    )


def test_rest_incident_custom_page(client, monkeypatch):
    query = Mock(return_value=[])

    monkeypatch.setattr(
        database,
        "get_incidents_page",
        query,
    )

    response = client.get(
        "/incidents?limit=100&offset=50"
    )

    assert response.status_code == 200

    query.assert_called_once_with(
        limit=100,
        offset=50,
    )


@pytest.mark.parametrize(
    "parameters",
    [
        "limit=0",
        "limit=101",
        "offset=-1",
        "offset=1000001",
        "limit=abc",
    ],
)
def test_rest_invalid_incident_pagination(
    client,
    monkeypatch,
    parameters,
):
    query = Mock(return_value=[])

    monkeypatch.setattr(
        database,
        "get_incidents_page",
        query,
    )

    response = client.get(
        f"/incidents?{parameters}"
    )

    assert response.status_code == 422
    query.assert_not_called()


def test_rest_pending_default_page(
    client,
    approval_path,
    reviewer_override,
    monkeypatch,
):
    query = Mock(return_value=[])

    monkeypatch.setattr(
        database,
        "list_pending_approvals_page",
        query,
    )

    response = client.get(approval_path)

    assert response.status_code == 200
    assert response.json() == []

    query.assert_called_once_with(
        limit=20,
        offset=0,
    )


def test_rest_pending_custom_page(
    client,
    approval_path,
    reviewer_override,
    monkeypatch,
):
    query = Mock(return_value=[])

    monkeypatch.setattr(
        database,
        "list_pending_approvals_page",
        query,
    )

    response = client.get(
        f"{approval_path}?limit=50&offset=100"
    )

    assert response.status_code == 200

    query.assert_called_once_with(
        limit=50,
        offset=100,
    )


@pytest.mark.parametrize(
    "parameters",
    [
        "limit=0",
        "limit=101",
        "offset=-1",
        "offset=1000001",
    ],
)
def test_rest_invalid_pending_pagination(
    client,
    approval_path,
    reviewer_override,
    monkeypatch,
    parameters,
):
    query = Mock(return_value=[])

    monkeypatch.setattr(
        database,
        "list_pending_approvals_page",
        query,
    )

    response = client.get(
        f"{approval_path}?{parameters}"
    )

    assert response.status_code == 422
    query.assert_not_called()


def test_pending_approval_authentication_preserved(
    client,
    approval_path,
    monkeypatch,
):
    query = Mock(return_value=[])

    monkeypatch.setattr(
        database,
        "list_pending_approvals_page",
        query,
    )

    response = client.get(approval_path)

    assert response.status_code in (401, 403, 503)
    query.assert_not_called()
