
from fastapi.testclient import TestClient

from src.main import app


client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "ai-incident-copilot",
    }


def test_create_incident_rejects_missing_required_fields():
    response = client.post(
        "/incidents",
        json={
            "title": "Database outage",
        },
    )

    assert response.status_code == 422


def test_get_nonexistent_incident_returns_404():
    from unittest.mock import patch

    with patch(
        "src.main.database.get_incident_by_id",
        return_value=None,
    ):
        response = client.get("/incidents/999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Incident not found"

# Deployment liveness contracts.


def test_deployment_liveness_response():
    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {
        "status": "alive",
        "service": "ai-incident-copilot",
    }


def test_deployment_liveness_content_type():
    response = client.get("/health/live")

    assert response.headers["content-type"].startswith(
        "application/json"
    )


def test_deployment_liveness_request_id():
    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.headers.get("X-Request-ID")


def test_deployment_liveness_repeated_requests():
    for _ in range(5):
        response = client.get("/health/live")

        assert response.status_code == 200
        assert response.json()["status"] == "alive"


def test_deployment_liveness_without_dependencies(monkeypatch):
    from src import main as application

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Liveness must not access dependencies"
        )

    monkeypatch.setattr(
        application.database,
        "get_connection",
        forbidden,
    )

    monkeypatch.setattr(
        application.database,
        "get_read_only_connection",
        forbidden,
    )

    monkeypatch.setattr(
        application.database,
        "init_db",
        forbidden,
    )

    monkeypatch.setattr(
        application,
        "AdvancedRetriever",
        forbidden,
    )

    monkeypatch.setattr(
        application,
        "build_approval_graph",
        forbidden,
    )

    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json()["status"] == "alive"


def test_deployment_liveness_preserves_legacy_health():
    live = client.get("/health/live")
    legacy = client.get("/health")

    assert live.status_code == 200
    assert live.json()["status"] == "alive"

    assert legacy.status_code == 200
    assert legacy.json() == {
        "status": "healthy",
        "service": "ai-incident-copilot",
    }

# Deployment lifecycle readiness contracts.


def _deployment_lifecycle_context(
    monkeypatch, fail_at=None
):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from src import main as application

    events = []
    simulated_app = SimpleNamespace(
        state=SimpleNamespace()
    )

    retriever = object()
    approval_graph = object()

    def record(stage):
        events.append(stage)

        assert (
            simulated_app.state.startup_complete
            is False
        )

        if stage == fail_at:
            raise RuntimeError(
                "Synthetic startup failure"
            )

    def initialize_database():
        record("database")

    def initialize_retriever():
        record("retriever")
        return retriever

    def initialize_checkpoint():
        record("checkpoint_setup")

    checkpoint = SimpleNamespace(
        setup=initialize_checkpoint
    )

    @contextmanager
    def open_checkpoint(path):
        record("checkpoint_open")

        try:
            yield checkpoint
        finally:
            events.append("checkpoint_close")

            assert (
                simulated_app.state.startup_complete
                is False
            )

    def initialize_approval_graph(value):
        assert value is checkpoint
        record("approval_graph")
        return approval_graph

    monkeypatch.setattr(
        application.database,
        "init_db",
        initialize_database,
    )

    monkeypatch.setattr(
        application,
        "AdvancedRetriever",
        initialize_retriever,
    )

    monkeypatch.setattr(
        application.SqliteSaver,
        "from_conn_string",
        staticmethod(open_checkpoint),
    )

    monkeypatch.setattr(
        application,
        "build_approval_graph",
        initialize_approval_graph,
    )

    return SimpleNamespace(
        application=application,
        app=simulated_app,
        events=events,
        retriever=retriever,
        approval_graph=approval_graph,
    )


def test_deployment_lifecycle_success(monkeypatch):
    import asyncio

    context = _deployment_lifecycle_context(
        monkeypatch
    )

    async def scenario():
        async with context.application.lifespan(
            context.app
        ):
            assert (
                context.app.state.startup_complete
                is True
            )

            assert (
                context.app.state.retriever
                is context.retriever
            )

            assert (
                context.app.state.approval_graph
                is context.approval_graph
            )

            assert context.events == [
                "database",
                "retriever",
                "checkpoint_open",
                "checkpoint_setup",
                "approval_graph",
            ]

        assert (
            context.app.state.startup_complete
            is False
        )

        assert context.events[-1] == "checkpoint_close"

    asyncio.run(scenario())


def test_deployment_lifecycle_failure_stages(
    monkeypatch
):
    import asyncio
    import pytest

    for stage in (
        "database",
        "retriever",
        "checkpoint_open",
        "checkpoint_setup",
        "approval_graph",
    ):
        context = _deployment_lifecycle_context(
            monkeypatch,
            fail_at=stage,
        )

        async def scenario():
            with pytest.raises(
                RuntimeError,
                match="Synthetic startup failure",
            ):
                async with context.application.lifespan(
                    context.app
                ):
                    pytest.fail(
                        "Failed startup must not yield"
                    )

            assert (
                context.app.state.startup_complete
                is False
            )

        asyncio.run(scenario())


def test_deployment_lifecycle_exception_cleanup(
    monkeypatch
):
    import asyncio
    import pytest

    context = _deployment_lifecycle_context(
        monkeypatch
    )

    async def scenario():
        with pytest.raises(
            RuntimeError,
            match="Synthetic runtime failure",
        ):
            async with context.application.lifespan(
                context.app
            ):
                assert (
                    context.app.state.startup_complete
                    is True
                )

                raise RuntimeError(
                    "Synthetic runtime failure"
                )

        assert (
            context.app.state.startup_complete
            is False
        )

        assert context.events[-1] == "checkpoint_close"

    asyncio.run(scenario())


def test_deployment_lifecycle_repeated_startup(
    monkeypatch
):
    import asyncio

    context = _deployment_lifecycle_context(
        monkeypatch
    )

    async def scenario():
        for _ in range(3):
            async with context.application.lifespan(
                context.app
            ):
                assert (
                    context.app.state.startup_complete
                    is True
                )

            assert (
                context.app.state.startup_complete
                is False
            )

        assert (
            context.events.count("checkpoint_close")
            == 3
        )

    asyncio.run(scenario())

# Incident database readiness contracts.


def _deployment_create_health_database(
    path, omitted_table=None
):
    import sqlite3
    from contextlib import closing

    tables = (
        "incidents",
        "approval_requests",
        "approval_audit_log",
        "approval_decision_claims",
        "incident_memories",
    )

    with closing(sqlite3.connect(path)) as connection:
        for table in tables:
            if table != omitted_table:
                connection.execute(
                    f"CREATE TABLE {table} "
                    "(id INTEGER PRIMARY KEY)"
                )

        connection.commit()


def test_deployment_incident_database_healthy(
    monkeypatch, tmp_path
):
    from src import main as application

    path = tmp_path / "healthy.db"

    _deployment_create_health_database(path)

    monkeypatch.setattr(
        application.database,
        "DATABASE_PATH",
        path,
    )

    before = path.read_bytes()

    assert application._check_incident_database()
    assert path.read_bytes() == before


def test_deployment_incident_database_missing(
    monkeypatch, tmp_path
):
    from src import main as application

    path = tmp_path / "missing.db"

    monkeypatch.setattr(
        application.database,
        "DATABASE_PATH",
        path,
    )

    assert not application._check_incident_database()
    assert not path.exists()


def test_deployment_incident_database_missing_tables(
    monkeypatch, tmp_path
):
    from src import main as application

    for table in (
        "incidents",
        "approval_requests",
        "approval_audit_log",
        "approval_decision_claims",
        "incident_memories",
    ):
        path = tmp_path / f"missing_{table}.db"

        _deployment_create_health_database(
            path,
            omitted_table=table,
        )

        monkeypatch.setattr(
            application.database,
            "DATABASE_PATH",
            path,
        )

        before = path.read_bytes()

        assert not application._check_incident_database()
        assert path.read_bytes() == before


def test_deployment_incident_database_corrupt(
    monkeypatch, tmp_path
):
    from src import main as application

    path = tmp_path / "corrupt.db"
    path.write_bytes(b"Not a valid SQLite database")

    monkeypatch.setattr(
        application.database,
        "DATABASE_PATH",
        path,
    )

    before = path.read_bytes()

    assert not application._check_incident_database()
    assert path.read_bytes() == before


def test_deployment_incident_database_directory(
    monkeypatch, tmp_path
):
    from src import main as application

    monkeypatch.setattr(
        application.database,
        "DATABASE_PATH",
        tmp_path,
    )

    assert not application._check_incident_database()


def test_deployment_incident_database_locked(
    monkeypatch, tmp_path
):
    import sqlite3
    import time
    from contextlib import closing
    from src import main as application

    path = tmp_path / "locked.db"

    _deployment_create_health_database(path)

    monkeypatch.setattr(
        application.database,
        "DATABASE_PATH",
        path,
    )

    with closing(sqlite3.connect(path)) as connection:

        connection.execute(
            "PRAGMA journal_mode = DELETE"
        )

        connection.execute("BEGIN EXCLUSIVE")

        try:
            started = time.monotonic()

            assert not application._check_incident_database()

            elapsed = time.monotonic() - started

            assert elapsed < 2.0

        finally:
            connection.rollback()

    assert application._check_incident_database()


def test_deployment_incident_database_read_only(
    monkeypatch, tmp_path
):
    import sqlite3
    from src import main as application

    path = tmp_path / "readonly.db"

    _deployment_create_health_database(path)

    monkeypatch.setattr(
        application.database,
        "DATABASE_PATH",
        path,
    )

    before = path.read_bytes()
    real_connect = sqlite3.connect
    calls = []
    statements = []

    def observe_connection(*args, **kwargs):
        calls.append((args, kwargs.copy()))

        connection = real_connect(*args, **kwargs)

        connection.set_trace_callback(
            statements.append
        )

        return connection

    monkeypatch.setattr(
        sqlite3,
        "connect",
        observe_connection,
    )

    assert application._check_incident_database()

    assert len(calls) == 1

    args, options = calls[0]

    assert len(args) == 1
    assert args[0].endswith("?mode=ro")
    assert options["uri"] is True
    assert options["timeout"] == 0.25

    assert any(
        statement.strip().upper()
        == "PRAGMA QUERY_ONLY = ON"
        for statement in statements
    )

    assert path.read_bytes() == before


def test_deployment_incident_database_no_initialization(
    monkeypatch, tmp_path
):
    from src import main as application

    path = tmp_path / "unavailable.db"

    monkeypatch.setattr(
        application.database,
        "DATABASE_PATH",
        path,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Health probes must not initialize databases"
        )

    monkeypatch.setattr(
        application.database,
        "init_db",
        forbidden,
    )

    monkeypatch.setattr(
        application.database,
        "get_connection",
        forbidden,
    )

    assert not application._check_incident_database()
    assert not path.exists()


def test_deployment_incident_database_connection_failure(
    monkeypatch, tmp_path
):
    import sqlite3
    from src import main as application

    path = tmp_path / "unavailable.db"

    _deployment_create_health_database(path)

    monkeypatch.setattr(
        application.database,
        "DATABASE_PATH",
        path,
    )

    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError(
            "Synthetic connection failure"
        )

    monkeypatch.setattr(
        sqlite3,
        "connect",
        unavailable,
    )

    assert not application._check_incident_database()


def test_deployment_incident_database_recovery(
    monkeypatch, tmp_path
):
    from src import main as application

    path = tmp_path / "recovery.db"

    monkeypatch.setattr(
        application.database,
        "DATABASE_PATH",
        path,
    )

    assert not application._check_incident_database()

    _deployment_create_health_database(path)

    assert application._check_incident_database()

    path.unlink()

    assert not application._check_incident_database()
    assert not path.exists()

# LangGraph checkpoint readiness contracts.


def _deployment_checkpoint_state(path):
    from types import SimpleNamespace

    return SimpleNamespace(
        state=SimpleNamespace(
            startup_complete=True,
            approval_graph=object(),
            checkpoint_db_path=path,
        )
    )


def _deployment_create_checkpoint_database(path):
    import sqlite3
    from contextlib import closing
    from langgraph.checkpoint.sqlite import SqliteSaver

    with closing(sqlite3.connect(path)) as connection:
        SqliteSaver(connection).setup()


def test_deployment_checkpoint_healthy(tmp_path):
    from src import main as application

    path = tmp_path / "checkpoint.sqlite"

    _deployment_create_checkpoint_database(path)

    simulated = _deployment_checkpoint_state(path)

    before = path.read_bytes()

    assert application._check_checkpoint_database(
        simulated
    )

    assert path.read_bytes() == before


def test_deployment_checkpoint_missing(tmp_path):
    from src import main as application

    path = tmp_path / "missing.sqlite"

    simulated = _deployment_checkpoint_state(path)

    assert not application._check_checkpoint_database(
        simulated
    )

    assert not path.exists()


def test_deployment_checkpoint_missing_tables(tmp_path):
    import sqlite3
    from contextlib import closing
    from src import main as application

    for table in ['checkpoints', 'writes']:
        path = tmp_path / f"missing_{table}.sqlite"

        _deployment_create_checkpoint_database(path)

        with closing(sqlite3.connect(path)) as connection:
            connection.execute(
                'DROP TABLE "' + table + '"'
            )
            connection.commit()

        simulated = _deployment_checkpoint_state(path)

        before = path.read_bytes()

        assert not application._check_checkpoint_database(
            simulated
        )

        assert path.read_bytes() == before


def test_deployment_checkpoint_corrupt(tmp_path):
    from src import main as application

    path = tmp_path / "corrupt.sqlite"
    path.write_bytes(b"Invalid checkpoint database")

    simulated = _deployment_checkpoint_state(path)

    before = path.read_bytes()

    assert not application._check_checkpoint_database(
        simulated
    )

    assert path.read_bytes() == before


def test_deployment_checkpoint_locked(tmp_path):
    import sqlite3
    import time
    from contextlib import closing
    from src import main as application

    path = tmp_path / "locked.sqlite"

    _deployment_create_checkpoint_database(path)

    simulated = _deployment_checkpoint_state(path)

    with closing(sqlite3.connect(path)) as connection:
        connection.execute(
            "PRAGMA journal_mode = DELETE"
        )

        connection.execute("BEGIN EXCLUSIVE")

        try:
            started = time.monotonic()

            assert not application._check_checkpoint_database(
                simulated
            )

            assert time.monotonic() - started < 2.0

        finally:
            connection.rollback()

    assert application._check_checkpoint_database(
        simulated
    )


def test_deployment_checkpoint_uninitialized(
    monkeypatch, tmp_path
):
    from src import main as application

    path = tmp_path / "unused.sqlite"

    simulated = _deployment_checkpoint_state(path)

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Uninitialized state must not probe SQLite"
        )

    monkeypatch.setattr(
        application,
        "_check_sqlite_tables",
        forbidden,
    )

    simulated.state.startup_complete = False

    assert not application._check_checkpoint_database(
        simulated
    )

    simulated.state.startup_complete = True
    simulated.state.approval_graph = None

    assert not application._check_checkpoint_database(
        simulated
    )

    simulated.state.approval_graph = object()
    simulated.state.checkpoint_db_path = None

    assert not application._check_checkpoint_database(
        simulated
    )

    assert not path.exists()


def test_deployment_checkpoint_no_workflow_execution(
    monkeypatch, tmp_path
):
    from src import main as application

    path = tmp_path / "checkpoint.sqlite"

    _deployment_create_checkpoint_database(path)

    simulated = _deployment_checkpoint_state(path)

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Health probes must not execute workflows"
        )

    class ProtectedGraph:
        invoke = staticmethod(forbidden)
        ainvoke = staticmethod(forbidden)
        get_state = staticmethod(forbidden)

    simulated.state.approval_graph = ProtectedGraph()

    monkeypatch.setattr(
        application,
        "build_approval_graph",
        forbidden,
    )

    monkeypatch.setattr(
        application.SqliteSaver,
        "from_conn_string",
        forbidden,
    )

    assert application._check_checkpoint_database(
        simulated
    )


def test_deployment_checkpoint_recovery(tmp_path):
    from src import main as application

    path = tmp_path / "recovery.sqlite"

    simulated = _deployment_checkpoint_state(path)

    assert not application._check_checkpoint_database(
        simulated
    )

    _deployment_create_checkpoint_database(path)

    assert application._check_checkpoint_database(
        simulated
    )

    path.unlink()

    assert not application._check_checkpoint_database(
        simulated
    )

    assert not path.exists()


def test_deployment_checkpoint_lifecycle_path(
    monkeypatch, tmp_path
):
    import asyncio

    configured = tmp_path / "custom_checkpoint.sqlite"

    monkeypatch.setenv(
        "APPROVAL_CHECKPOINT_DB",
        str(configured),
    )

    context = _deployment_lifecycle_context(
        monkeypatch
    )

    async def scenario():
        async with context.application.lifespan(
            context.app
        ):
            assert (
                context.app.state.checkpoint_db_path
                == str(configured)
            )

            assert (
                context.app.state.startup_complete
                is True
            )

        assert (
            context.app.state.checkpoint_db_path
            is None
        )

        assert (
            context.app.state.startup_complete
            is False
        )

    asyncio.run(scenario())

    assert not configured.exists()


def test_deployment_checkpoint_failed_startup(
    monkeypatch
):
    import asyncio
    import pytest

    context = _deployment_lifecycle_context(
        monkeypatch,
        fail_at="approval_graph",
    )

    async def scenario():
        with pytest.raises(
            RuntimeError,
            match="Synthetic startup failure",
        ):
            async with context.application.lifespan(
                context.app
            ):
                pytest.fail(
                    "Failed startup must not yield"
                )

        assert (
            context.app.state.checkpoint_db_path
            is None
        )

        assert (
            context.app.state.startup_complete
            is False
        )

    asyncio.run(scenario())

# Retrieval storage readiness contracts.


def _deployment_retrieval_health_state(collection):
    from types import SimpleNamespace

    incident_retriever = SimpleNamespace(
        collection=collection
    )

    advanced_retriever = SimpleNamespace(
        retriever=incident_retriever
    )

    return SimpleNamespace(
        state=SimpleNamespace(
            startup_complete=True,
            retriever=advanced_retriever,
        )
    )


def test_deployment_retrieval_health_nonempty():
    from types import SimpleNamespace
    from src import main as application

    simulated = _deployment_retrieval_health_state(
        SimpleNamespace(count=lambda: 12)
    )

    assert application._check_retrieval_storage(
        simulated
    )


def test_deployment_retrieval_health_empty():
    from types import SimpleNamespace
    from src import main as application

    simulated = _deployment_retrieval_health_state(
        SimpleNamespace(count=lambda: 0)
    )

    assert application._check_retrieval_storage(
        simulated
    )


def test_deployment_retrieval_health_missing_retriever():
    from src import main as application

    simulated = _deployment_retrieval_health_state(
        None
    )

    simulated.state.retriever.retriever = None

    assert not application._check_retrieval_storage(
        simulated
    )

    del simulated.state.retriever.retriever

    assert not application._check_retrieval_storage(
        simulated
    )

    simulated.state.retriever = None

    assert not application._check_retrieval_storage(
        simulated
    )

    del simulated.state.retriever

    assert not application._check_retrieval_storage(
        simulated
    )


def test_deployment_retrieval_health_missing_collection():
    from src import main as application

    simulated = _deployment_retrieval_health_state(
        None
    )

    assert not application._check_retrieval_storage(
        simulated
    )

    del simulated.state.retriever.retriever.collection

    assert not application._check_retrieval_storage(
        simulated
    )


def test_deployment_retrieval_health_access_failure():
    from types import SimpleNamespace
    from src import main as application

    def unavailable():
        raise RuntimeError(
            "Synthetic retrieval storage failure"
        )

    simulated = _deployment_retrieval_health_state(
        SimpleNamespace(count=unavailable)
    )

    assert not application._check_retrieval_storage(
        simulated
    )


def test_deployment_retrieval_health_invalid_counts():
    from types import SimpleNamespace
    from src import main as application

    for invalid in (
        None, -1, True, False, "3", 1.5, [], {}
    ):
        simulated = _deployment_retrieval_health_state(
            SimpleNamespace(count=lambda: invalid)
        )

        assert not application._check_retrieval_storage(
            simulated
        )


def test_deployment_retrieval_health_incomplete_startup():
    from types import SimpleNamespace
    from src import main as application

    calls = []

    def count():
        calls.append("count")
        return 0

    simulated = _deployment_retrieval_health_state(
        SimpleNamespace(count=count)
    )

    simulated.state.startup_complete = False

    assert not application._check_retrieval_storage(
        simulated
    )

    del simulated.state.startup_complete

    assert not application._check_retrieval_storage(
        simulated
    )

    assert calls == []


def test_deployment_retrieval_health_recovery():
    from types import SimpleNamespace
    from src import main as application

    available = False

    def count():
        if not available:
            raise RuntimeError(
                "Synthetic storage unavailable"
            )

        return 5

    simulated = _deployment_retrieval_health_state(
        SimpleNamespace(count=count)
    )

    assert not application._check_retrieval_storage(
        simulated
    )

    available = True

    assert application._check_retrieval_storage(
        simulated
    )

    available = False

    assert not application._check_retrieval_storage(
        simulated
    )


def test_deployment_retrieval_health_count_only(
    monkeypatch
):
    import urllib.request
    from src import main as application

    calls = []

    def forbidden(*args, **kwargs):
        calls.append("forbidden")

        raise AssertionError(
            "Unexpected health probe operation"
        )

    class ProtectedCollection:
        def count(self):
            calls.append("count")
            return 3

        query = staticmethod(forbidden)
        get = staticmethod(forbidden)
        add = staticmethod(forbidden)
        update = staticmethod(forbidden)
        upsert = staticmethod(forbidden)
        delete = staticmethod(forbidden)

    simulated = _deployment_retrieval_health_state(
        ProtectedCollection()
    )

    monkeypatch.setattr(
        application,
        "AdvancedRetriever",
        forbidden,
    )

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        forbidden,
    )

    monkeypatch.setattr(
        urllib.request.OpenerDirector,
        "open",
        forbidden,
    )

    assert application._check_retrieval_storage(
        simulated
    )

    assert calls == ["count"]


def test_deployment_retrieval_health_real_collection(
    tmp_path
):
    import chromadb
    import uuid
    from types import SimpleNamespace
    from src import main as application
    from src.advanced_retrieval import AdvancedRetriever
    from src.retrieval import IncidentRetriever

    client = chromadb.PersistentClient(
        path=str(tmp_path / "health_chroma")
    )

    name = "health_" + uuid.uuid4().hex

    collection = client.create_collection(
        name=name,
        embedding_function=None,
    )

    try:
        incident = IncidentRetriever.__new__(
            IncidentRetriever
        )

        incident.collection = collection

        advanced = AdvancedRetriever(
            retriever=incident
        )

        simulated = SimpleNamespace(
            state=SimpleNamespace(
                startup_complete=True,
                retriever=advanced,
            )
        )

        assert collection.count() == 0

        assert application._check_retrieval_storage(
            simulated
        )

        collection.add(
            ids=["synthetic-health-document"],
            documents=["Synthetic health test"],
            embeddings=[[1.0, 0.0, 0.0]],
        )

        before = collection.get(
            include=[
                "documents",
                "metadatas",
                "embeddings",
            ]
        )

        assert collection.count() == 1

        for _ in range(3):
            assert application._check_retrieval_storage(
                simulated
            )

        after = collection.get(
            include=[
                "documents",
                "metadatas",
                "embeddings",
            ]
        )

        for key in ("ids", "documents", "metadatas"):
            assert before[key] == after[key]

        assert (
            before["embeddings"].tolist()
            == after["embeddings"].tolist()
        )

        assert collection.count() == 1

    finally:
        client.delete_collection(name)

    assert not application._check_retrieval_storage(
        simulated
    )

# Integrated deployment readiness contracts.


def _deployment_configure_readiness(
    monkeypatch,
    startup=True,
    incident=True,
    checkpoint=True,
    retrieval=True,
):
    from src import main as application

    calls = []

    monkeypatch.setattr(
        application.app.state,
        "startup_complete",
        startup,
        raising=False,
    )

    def incident_probe():
        calls.append("incident")
        return incident

    def checkpoint_probe(app):
        assert app is application.app
        calls.append("checkpoint")
        return checkpoint

    def retrieval_probe(app):
        assert app is application.app
        calls.append("retrieval")
        return retrieval

    monkeypatch.setattr(
        application,
        "_check_incident_database",
        incident_probe,
    )

    monkeypatch.setattr(
        application,
        "_check_checkpoint_database",
        checkpoint_probe,
    )

    monkeypatch.setattr(
        application,
        "_check_retrieval_storage",
        retrieval_probe,
    )

    return calls


def _deployment_assert_readiness_response(
    response, ready
):
    assert response.status_code == (
        200 if ready else 503
    )

    assert response.json() == {
        "status": "ready" if ready else "not_ready",
        "service": "ai-incident-copilot",
    }

    assert response.headers["content-type"].startswith(
        "application/json"
    )

    assert (
        response.headers.get("cache-control")
        == "no-store"
    )


def test_deployment_readiness_all_healthy(
    monkeypatch
):
    calls = _deployment_configure_readiness(
        monkeypatch
    )

    response = client.get("/health/ready")

    _deployment_assert_readiness_response(
        response, True
    )

    assert calls == [
        "incident",
        "checkpoint",
        "retrieval",
    ]


def test_deployment_readiness_incomplete_startup(
    monkeypatch
):
    calls = _deployment_configure_readiness(
        monkeypatch,
        startup=False,
    )

    response = client.get("/health/ready")

    _deployment_assert_readiness_response(
        response, False
    )

    assert calls == []


def test_deployment_readiness_missing_startup_flag(
    monkeypatch
):
    from src import main as application

    calls = _deployment_configure_readiness(
        monkeypatch
    )

    monkeypatch.delattr(
        application.app.state,
        "startup_complete",
    )

    response = client.get("/health/ready")

    _deployment_assert_readiness_response(
        response, False
    )

    assert calls == []


def test_deployment_readiness_incident_failure(
    monkeypatch
):
    calls = _deployment_configure_readiness(
        monkeypatch,
        incident=False,
    )

    response = client.get("/health/ready")

    _deployment_assert_readiness_response(
        response, False
    )

    assert calls == ["incident"]


def test_deployment_readiness_checkpoint_failure(
    monkeypatch
):
    calls = _deployment_configure_readiness(
        monkeypatch,
        checkpoint=False,
    )

    response = client.get("/health/ready")

    _deployment_assert_readiness_response(
        response, False
    )

    assert calls == [
        "incident",
        "checkpoint",
    ]


def test_deployment_readiness_retrieval_failure(
    monkeypatch
):
    calls = _deployment_configure_readiness(
        monkeypatch,
        retrieval=False,
    )

    response = client.get("/health/ready")

    _deployment_assert_readiness_response(
        response, False
    )

    assert calls == [
        "incident",
        "checkpoint",
        "retrieval",
    ]


def test_deployment_readiness_all_dependencies_failed(
    monkeypatch
):
    calls = _deployment_configure_readiness(
        monkeypatch,
        incident=False,
        checkpoint=False,
        retrieval=False,
    )

    response = client.get("/health/ready")

    _deployment_assert_readiness_response(
        response, False
    )

    assert calls == ["incident"]


def test_deployment_readiness_exception_sanitization(
    monkeypatch
):
    from src import main as application

    marker = (
        "synthetic-private-path-and-secret-marker"
    )

    def unavailable(*args, **kwargs):
        raise RuntimeError(marker)

    for name in (
        "_check_incident_database",
        "_check_checkpoint_database",
        "_check_retrieval_storage",
    ):
        _deployment_configure_readiness(
            monkeypatch
        )

        monkeypatch.setattr(
            application,
            name,
            unavailable,
        )

        response = client.get("/health/ready")

        _deployment_assert_readiness_response(
            response, False
        )

        assert marker not in response.text


def test_deployment_readiness_invalid_probe_results(
    monkeypatch
):
    from src import main as application

    for name in (
        "_check_incident_database",
        "_check_checkpoint_database",
        "_check_retrieval_storage",
    ):
        for invalid in (
            None, 1, "healthy", [], {}
        ):
            _deployment_configure_readiness(
                monkeypatch
            )

            def invalid_probe(*args, **kwargs):
                return invalid

            monkeypatch.setattr(
                application,
                name,
                invalid_probe,
            )

            response = client.get("/health/ready")

            _deployment_assert_readiness_response(
                response, False
            )


def test_deployment_readiness_recovery(
    monkeypatch
):
    from src import main as application

    _deployment_configure_readiness(
        monkeypatch
    )

    available = False

    def incident_probe():
        return available

    monkeypatch.setattr(
        application,
        "_check_incident_database",
        incident_probe,
    )

    for state in (
        False, True, False, True
    ):
        available = state

        response = client.get("/health/ready")

        _deployment_assert_readiness_response(
            response, state
        )


def test_deployment_readiness_liveness_independence(
    monkeypatch
):
    calls = _deployment_configure_readiness(
        monkeypatch,
        incident=False,
    )

    readiness = client.get("/health/ready")
    liveness = client.get("/health/live")
    legacy = client.get("/health")

    _deployment_assert_readiness_response(
        readiness, False
    )

    assert liveness.status_code == 200
    assert liveness.json() == {
        "status": "alive",
        "service": "ai-incident-copilot",
    }

    assert legacy.status_code == 200
    assert legacy.json() == {
        "status": "healthy",
        "service": "ai-incident-copilot",
    }

    assert calls == ["incident"]


def test_deployment_readiness_request_id(
    monkeypatch
):
    for healthy in (True, False):
        _deployment_configure_readiness(
            monkeypatch,
            incident=healthy,
        )

        response = client.get("/health/ready")

        _deployment_assert_readiness_response(
            response, healthy
        )

        assert response.headers.get(
            "X-Request-ID"
        )


def test_deployment_readiness_no_external_transport(
    monkeypatch
):
    import urllib.request

    calls = _deployment_configure_readiness(
        monkeypatch
    )

    external_calls = []

    def forbidden(*args, **kwargs):
        external_calls.append("transport")

        raise AssertionError(
            "Unexpected external transport"
        )

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        forbidden,
    )

    monkeypatch.setattr(
        urllib.request.OpenerDirector,
        "open",
        forbidden,
    )

    response = client.get("/health/ready")

    _deployment_assert_readiness_response(
        response, True
    )

    assert external_calls == []

    assert calls == [
        "incident",
        "checkpoint",
        "retrieval",
    ]


def test_deployment_readiness_openapi_contract():
    response = client.get("/openapi.json")

    assert response.status_code == 200

    operation = response.json()["paths"][
        "/health/ready"
    ]["get"]

    assert "200" in operation["responses"]
    assert "503" in operation["responses"]


def _deployment_run_security_probe(status, payload, redirect=False):
    import json
    import os
    import subprocess
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from pathlib import Path

    dockerfile = (
        Path(__file__).resolve().parents[1] / "Dockerfile"
    )

    instruction = next(
        line for line in dockerfile.read_text().splitlines()
        if line.startswith("HEALTHCHECK ")
    )

    command = json.loads(
        instruction.split(" CMD ", 1)[1]
    )

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append(self.path)

            if self.path == "/redirect-target":
                body = json.dumps({
                    "status": "alive",
                    "service": "ai-incident-copilot",
                }).encode()

                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(status)

            if redirect:
                self.send_header(
                    "Location",
                    "/redirect-target",
                )

            self.send_header(
                "Content-Length", str(len(payload))
            )

            self.end_headers()

            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = HTTPServer(("127.0.0.1", 0), Handler)

    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.02},
        daemon=True,
    )

    thread.start()

    try:
        original_url = (
            "http://127.0.0.1:8000/health/live"
        )

        assert command[2].count(original_url) == 1

        probe = command[2].replace(
            original_url,
            f"http://127.0.0.1:{server.server_port}/health/live",
            1,
        )

        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=8,
            env={
                **os.environ,
                "HTTP_PROXY": "http://127.0.0.1:1",
                "http_proxy": "http://127.0.0.1:1",
                "NO_PROXY": "",
                "no_proxy": "",
            },
        )

        return result.returncode, list(requests)

    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _deployment_security_health_payload():
    import json

    return json.dumps({
        "status": "alive",
        "service": "ai-incident-copilot",
    }).encode()


def test_deployment_probe_security_valid_response():
    result, requests = _deployment_run_security_probe(
        200, _deployment_security_health_payload()
    )

    assert result == 0
    assert requests == ["/health/live"]


def test_deployment_probe_security_redirects():
    for status in (301, 302, 303, 307, 308):
        result, requests = _deployment_run_security_probe(
            status, b"", redirect=True
        )

        assert result == 1, status
        assert requests == ["/health/live"], status


def test_deployment_probe_security_exact_size_limit():
    payload = _deployment_security_health_payload()

    payload += b" " * (1024 - len(payload))

    assert len(payload) == 1024

    result, requests = _deployment_run_security_probe(
        200, payload
    )

    assert result == 0
    assert requests == ["/health/live"]


def test_deployment_probe_security_oversized_response():
    payload = _deployment_security_health_payload()

    payload += b" " * (1025 - len(payload))

    assert len(payload) == 1025

    result, requests = _deployment_run_security_probe(
        200, payload
    )

    assert result == 1
    assert requests == ["/health/live"]


def test_deployment_probe_security_oversized_valid_prefix():
    payload = _deployment_security_health_payload()

    payload += b" " * (1024 - len(payload))
    payload += b"unexpected trailing content"

    result, requests = _deployment_run_security_probe(
        200, payload
    )

    assert result == 1
    assert requests == ["/health/live"]


def test_deployment_probe_security_large_response():
    payload = _deployment_security_health_payload()

    payload += b" " * 65536

    result, requests = _deployment_run_security_probe(
        200, payload
    )

    assert result == 1
    assert requests == ["/health/live"]


def test_deployment_probe_security_invalid_json():
    result, requests = _deployment_run_security_probe(
        200, b"not valid JSON"
    )

    assert result == 1
    assert requests == ["/health/live"]


def test_deployment_probe_security_failure_status():
    for status in (401, 403, 404, 500, 503):
        result, requests = _deployment_run_security_probe(
            status, _deployment_security_health_payload()
        )

        assert result == 1, status
        assert requests == ["/health/live"], status


def test_deployment_probe_security_wrong_identity():
    import json

    payload = json.dumps({
        "status": "alive",
        "service": "unexpected-service",
    }).encode()

    result, requests = _deployment_run_security_probe(
        200, payload
    )

    assert result == 1
    assert requests == ["/health/live"]
