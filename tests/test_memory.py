
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from src.memory_schemas import (
    MAX_INCIDENT_ID,
    VerifiedMemoryInput,
    EpisodicMemory,
)


@pytest.fixture
def verified_data():
    return {
        "incident_id": 1,
        "service_name": "database",
        "symptom_summary": "Database connection timeouts",
        "verified_root_cause": "Connection pool exhaustion",
        "verified_resolution": "Corrected connection handling",
        "verification_evidence": "Timeout errors stopped",
        "verified_by": "synthetic-reviewer",
        "verified_at": datetime.now(timezone.utc),
    }


@pytest.fixture
def memory_data(verified_data):
    now = datetime.now(timezone.utc)

    return {
        **verified_data,
        "memory_id": 1,
        "created_at": now,
        "expires_at": now + timedelta(days=30),
        "status": "active",
    }


# --------------------------------------------------
# Valid memory schemas
# --------------------------------------------------

def test_valid_verified_memory_input(verified_data):
    memory = VerifiedMemoryInput(**verified_data)

    assert memory.incident_id == 1
    assert memory.service_name == "database"


def test_valid_episodic_memory(memory_data):
    memory = EpisodicMemory(**memory_data)

    assert memory.memory_id == 1
    assert memory.status == "active"
    assert memory.expires_at > memory.created_at


# --------------------------------------------------
# Incident identifier validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "invalid_id",
    [
        True,
        False,
        "1",
        1.0,
        0,
        -1,
        None,
        MAX_INCIDENT_ID + 1,
    ],
)
def test_invalid_incident_id(verified_data, invalid_id):
    verified_data["incident_id"] = invalid_id

    with pytest.raises(ValidationError):
        VerifiedMemoryInput(**verified_data)


@pytest.mark.parametrize("incident_id", [1, MAX_INCIDENT_ID])
def test_valid_incident_id_boundaries(
    verified_data,
    incident_id,
):
    verified_data["incident_id"] = incident_id

    memory = VerifiedMemoryInput(**verified_data)

    assert memory.incident_id == incident_id


# --------------------------------------------------
# Required text validation
# --------------------------------------------------

TEXT_FIELDS = [
    "service_name",
    "symptom_summary",
    "verified_root_cause",
    "verified_resolution",
    "verification_evidence",
    "verified_by",
]


@pytest.mark.parametrize("field", TEXT_FIELDS)
@pytest.mark.parametrize("invalid_value", ["", "   ", None, 123])
def test_invalid_memory_text(
    verified_data,
    field,
    invalid_value,
):
    verified_data[field] = invalid_value

    with pytest.raises(ValidationError):
        VerifiedMemoryInput(**verified_data)


@pytest.mark.parametrize("field", TEXT_FIELDS)
def test_missing_required_memory_field(verified_data, field):
    del verified_data[field]

    with pytest.raises(ValidationError):
        VerifiedMemoryInput(**verified_data)


@pytest.mark.parametrize(
    "field,max_length",
    [
        ("service_name", 200),
        ("symptom_summary", 2000),
        ("verified_root_cause", 2000),
        ("verified_resolution", 3000),
        ("verification_evidence", 3000),
        ("verified_by", 200),
    ],
)
def test_memory_text_length_limit(
    verified_data,
    field,
    max_length,
):
    verified_data[field] = "x" * (max_length + 1)

    with pytest.raises(ValidationError):
        VerifiedMemoryInput(**verified_data)


@pytest.mark.parametrize(
    "field,max_length",
    [
        ("service_name", 200),
        ("symptom_summary", 2000),
        ("verified_root_cause", 2000),
        ("verified_resolution", 3000),
        ("verification_evidence", 3000),
        ("verified_by", 200),
    ],
)
def test_memory_text_length_boundary(
    verified_data,
    field,
    max_length,
):
    verified_data[field] = "x" * max_length

    memory = VerifiedMemoryInput(**verified_data)

    assert len(getattr(memory, field)) == max_length


def test_memory_text_whitespace_normalization(verified_data):
    verified_data["service_name"] = "  database  "

    memory = VerifiedMemoryInput(**verified_data)

    assert memory.service_name == "database"


def test_unexpected_memory_field(verified_data):
    verified_data["unexpected_field"] = "invalid"

    with pytest.raises(ValidationError):
        VerifiedMemoryInput(**verified_data)


def test_memory_schema_is_frozen(verified_data):
    memory = VerifiedMemoryInput(**verified_data)

    with pytest.raises(ValidationError):
        memory.service_name = "network"


# --------------------------------------------------
# Verification timestamp validation
# --------------------------------------------------

def test_future_verification_timestamp(verified_data):
    verified_data["verified_at"] = (
        datetime.now(timezone.utc) + timedelta(days=1)
    )

    with pytest.raises(ValidationError):
        VerifiedMemoryInput(**verified_data)


def test_naive_verification_timestamp(verified_data):
    verified_data["verified_at"] = datetime.now()

    with pytest.raises(ValidationError):
        VerifiedMemoryInput(**verified_data)


def test_string_verification_timestamp(verified_data):
    verified_data["verified_at"] = (
        verified_data["verified_at"].isoformat()
    )

    with pytest.raises(ValidationError):
        VerifiedMemoryInput(**verified_data)


def test_verification_timestamp_normalized_to_utc(verified_data):
    original = verified_data["verified_at"]

    offset = timezone(timedelta(hours=5, minutes=30))

    verified_data["verified_at"] = original.astimezone(offset)

    memory = VerifiedMemoryInput(**verified_data)

    assert memory.verified_at == original
    assert memory.verified_at.tzinfo == timezone.utc


# --------------------------------------------------
# Persistent memory identifier validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "invalid_id",
    [
        True,
        "1",
        1.0,
        0,
        -1,
        None,
        MAX_INCIDENT_ID + 1,
    ],
)
def test_invalid_memory_id(memory_data, invalid_id):
    memory_data["memory_id"] = invalid_id

    with pytest.raises(ValidationError):
        EpisodicMemory(**memory_data)


# --------------------------------------------------
# Memory status validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "status",
    ["active", "revoked", "expired"],
)
def test_valid_memory_status(memory_data, status):
    memory_data["status"] = status

    memory = EpisodicMemory(**memory_data)

    assert memory.status == status


@pytest.mark.parametrize(
    "status",
    ["pending", "deleted", "ACTIVE", "", None, True],
)
def test_invalid_memory_status(memory_data, status):
    memory_data["status"] = status

    with pytest.raises(ValidationError):
        EpisodicMemory(**memory_data)


def test_default_memory_status(memory_data):
    del memory_data["status"]

    memory = EpisodicMemory(**memory_data)

    assert memory.status == "active"


# --------------------------------------------------
# Memory lifecycle validation
# --------------------------------------------------

def test_memory_created_before_verification(memory_data):
    memory_data["created_at"] = (
        memory_data["verified_at"] - timedelta(seconds=1)
    )

    with pytest.raises(ValidationError):
        EpisodicMemory(**memory_data)


def test_future_memory_creation(memory_data):
    memory_data["created_at"] = (
        datetime.now(timezone.utc) + timedelta(days=1)
    )

    with pytest.raises(ValidationError):
        EpisodicMemory(**memory_data)


@pytest.mark.parametrize("offset_seconds", [0, -1])
def test_invalid_memory_expiration(
    memory_data,
    offset_seconds,
):
    memory_data["expires_at"] = (
        memory_data["created_at"]
        + timedelta(seconds=offset_seconds)
    )

    with pytest.raises(ValidationError):
        EpisodicMemory(**memory_data)


@pytest.mark.parametrize("field", ["created_at", "expires_at"])
def test_naive_memory_timestamp(memory_data, field):
    memory_data[field] = memory_data[field].replace(tzinfo=None)

    with pytest.raises(ValidationError):
        EpisodicMemory(**memory_data)


@pytest.mark.parametrize("field", ["created_at", "expires_at"])
def test_memory_timestamp_normalized_to_utc(
    memory_data,
    field,
):
    original = memory_data[field]

    offset = timezone(timedelta(hours=5, minutes=30))

    memory_data[field] = original.astimezone(offset)

    memory = EpisodicMemory(**memory_data)

    assert getattr(memory, field) == original
    assert getattr(memory, field).tzinfo == timezone.utc

# --------------------------------------------------
# Working memory initialization and isolation
# --------------------------------------------------

from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

from src.memory import initialize_working_memory

from src.investigation import (
    prepare_incident_node,
    investigation_graph,
)

from src.multi_agent_investigation import (
    multi_agent_investigation_graph,
)


@pytest.fixture
def sample_incident():
    return {
        "id": 1,
        "title": "Database timeout",
        "description": "Database connections are timing out.",
        "severity": "medium",
        "service_name": "database",
        "status": "open",
    }


def test_working_memory_initialization():
    memory = initialize_working_memory()

    assert set(memory) == {
        "investigation_id",
        "historical_memories",
    }

    assert memory["historical_memories"] == ()


def test_working_memory_uuid_version():
    memory = initialize_working_memory()

    assert UUID(memory["investigation_id"]).version == 4


def test_working_memory_unique_identity():
    first = initialize_working_memory()
    second = initialize_working_memory()

    assert (
        first["investigation_id"]
        != second["investigation_id"]
    )


def test_working_memory_independent_containers():
    first = initialize_working_memory()
    second = initialize_working_memory()

    assert first is not second


def test_working_memory_mutation_isolation(memory_data):
    first = initialize_working_memory()
    second = initialize_working_memory()

    first["historical_memories"] = (
        EpisodicMemory(**memory_data),
    )

    assert len(first["historical_memories"]) == 1
    assert second["historical_memories"] == ()


def test_working_memory_concurrent_initialization():
    with ThreadPoolExecutor(max_workers=8) as executor:
        memories = list(
            executor.map(
                lambda _: initialize_working_memory(),
                range(100),
            )
        )

    identities = {
        memory["investigation_id"]
        for memory in memories
    }

    assert len(identities) == 100

    assert all(
        memory["historical_memories"] == ()
        for memory in memories
    )


# --------------------------------------------------
# Shared preparation node integration
# --------------------------------------------------

def test_preparation_initializes_working_memory(
    sample_incident,
):
    result = prepare_incident_node({
        "incident": sample_incident,
        "request_id": "test-request",
    })

    assert "working_memory" in result

    assert (
        result["working_memory"]["historical_memories"]
        == ()
    )


def test_preparation_preserves_incident_context(
    sample_incident,
):
    result = prepare_incident_node({
        "incident": sample_incident,
    })

    context = result["context"]

    assert context["incident_id"] == sample_incident["id"]
    assert context["title"] == sample_incident["title"]
    assert context["description"] == sample_incident["description"]
    assert context["service_name"] == sample_incident["service_name"]


def test_preparation_repeated_request_isolation(
    sample_incident,
):
    state = {
        "incident": sample_incident,
        "request_id": "same-request-id",
    }

    first = prepare_incident_node(state)
    second = prepare_incident_node(state)

    assert (
        first["working_memory"]["investigation_id"]
        != second["working_memory"]["investigation_id"]
    )


def test_preparation_replaces_previous_working_memory(
    sample_incident,
    memory_data,
):
    previous = initialize_working_memory()

    previous["historical_memories"] = (
        EpisodicMemory(**memory_data),
    )

    result = prepare_incident_node({
        "incident": sample_incident,
        "working_memory": previous,
    })

    current = result["working_memory"]

    assert current["historical_memories"] == ()

    assert (
        current["investigation_id"]
        != previous["investigation_id"]
    )

    assert len(previous["historical_memories"]) == 1


def test_preparation_does_not_modify_incident(
    sample_incident,
):
    original = sample_incident.copy()

    prepare_incident_node({
        "incident": sample_incident,
    })

    assert sample_incident == original


def test_invalid_incident_rejected_during_preparation(
    sample_incident,
):
    sample_incident["description"] = ""

    with pytest.raises(ValueError):
        prepare_incident_node({
            "incident": sample_incident,
        })


# --------------------------------------------------
# Graph-level working memory isolation
# --------------------------------------------------

@pytest.fixture(
    params=["single_agent", "multi_agent"]
)
def compiled_investigation_graph(request):
    if request.param == "single_agent":
        return investigation_graph

    return multi_agent_investigation_graph


def make_special_request_state(sample_incident):
    return {
        "incident": {
            **sample_incident,
            "description": "Help",
        },
        "model": "qwen2.5:3b",
        "retriever": None,
        "request_id": "memory-test",
    }


def invoke_preparation_only(graph, state):
    return graph.invoke(
        state,
        interrupt_after=["prepare_incident"],
    )


def test_graph_initializes_working_memory(
    compiled_investigation_graph,
    sample_incident,
):
    result = invoke_preparation_only(
        compiled_investigation_graph,
        make_special_request_state(sample_incident),
    )

    assert "working_memory" in result

    assert (
        result["working_memory"]["historical_memories"]
        == ()
    )


def test_graph_repeated_invocation_isolation(
    compiled_investigation_graph,
    sample_incident,
):
    state = make_special_request_state(sample_incident)

    first = invoke_preparation_only(
        compiled_investigation_graph,
        state,
    )

    second = invoke_preparation_only(
        compiled_investigation_graph,
        state,
    )

    assert (
        first["working_memory"]["investigation_id"]
        != second["working_memory"]["investigation_id"]
    )


def test_graph_discards_previous_historical_memory(
    compiled_investigation_graph,
    sample_incident,
    memory_data,
):
    previous = initialize_working_memory()

    previous["historical_memories"] = (
        EpisodicMemory(**memory_data),
    )

    state = make_special_request_state(sample_incident)
    state["working_memory"] = previous

    result = invoke_preparation_only(
        compiled_investigation_graph,
        state,
    )

    assert (
        result["working_memory"]["historical_memories"]
        == ()
    )

    assert (
        result["working_memory"]["investigation_id"]
        != previous["investigation_id"]
    )


def test_graph_concurrent_invocation_isolation(
    compiled_investigation_graph,
    sample_incident,
):
    def run(index):
        incident = {
            **sample_incident,
            "id": index + 1,
        }

        state = make_special_request_state(incident)

        result = invoke_preparation_only(
            compiled_investigation_graph,
            state,
        )

        return (
            result["working_memory"]["investigation_id"],
            result["context"]["incident_id"],
            result["working_memory"]["historical_memories"],
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run, range(20)))

    assert len({result[0] for result in results}) == 20

    assert {result[1] for result in results} == set(
        range(1, 21)
    )

    assert all(result[2] == () for result in results)


def test_cross_architecture_memory_isolation(
    sample_incident,
):
    state = make_special_request_state(sample_incident)

    single = invoke_preparation_only(
        investigation_graph,
        state,
    )

    multi = invoke_preparation_only(
        multi_agent_investigation_graph,
        state,
    )

    assert (
        single["working_memory"]["investigation_id"]
        != multi["working_memory"]["investigation_id"]
    )

    assert single["working_memory"]["historical_memories"] == ()
    assert multi["working_memory"]["historical_memories"] == ()

# =========================================================
# Persistent episodic memory tests
# =========================================================

import sqlite3
import subprocess
import sys

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from src import database
from src.memory import (
    store_verified_memory,
    get_memory_by_id,
)


@pytest.fixture
def persistent_memory_db(tmp_path, monkeypatch):
    """Provide an isolated database for persistent memory tests."""

    monkeypatch.setattr(
        database,
        "DATABASE_PATH",
        tmp_path / "memory_test.db",
    )

    database.init_db()

    return database


@pytest.fixture
def persistent_memory_input(
    persistent_memory_db,
    verified_data,
):
    incident = database.create_incident(
        "Database timeout",
        "Synthetic database connection failure",
        "medium",
        "database",
    )

    return VerifiedMemoryInput(
        **{
            **verified_data,
            "incident_id": incident["id"],
            "service_name": "database",
        }
    )


@pytest.fixture
def stored_episodic_memory(persistent_memory_input):
    return store_verified_memory(
        persistent_memory_input
    )


def test_persistent_memory_storage(
    persistent_memory_input,
):
    stored = store_verified_memory(
        persistent_memory_input
    )

    assert isinstance(stored, EpisodicMemory)
    assert stored.memory_id > 0
    assert stored.status == "active"

    for key, value in (
        persistent_memory_input.model_dump().items()
    ):
        assert getattr(stored, key) == value


def test_persistent_memory_retention(
    stored_episodic_memory,
):
    stored = stored_episodic_memory

    assert stored.created_at >= stored.verified_at

    assert (
        stored.expires_at - stored.created_at
        == timedelta(days=30)
    )


def test_persistent_memory_round_trip(
    stored_episodic_memory,
):
    stored = stored_episodic_memory

    retrieved = get_memory_by_id(stored.memory_id)

    assert retrieved == stored
    assert retrieved is not stored


def test_persistent_memory_utc_timestamps(
    stored_episodic_memory,
):
    retrieved = get_memory_by_id(
        stored_episodic_memory.memory_id
    )

    for field in (
        "verified_at",
        "created_at",
        "expires_at",
    ):
        value = getattr(retrieved, field)

        assert isinstance(value, datetime)
        assert value.tzinfo == timezone.utc


def test_persistent_memory_missing_record(
    persistent_memory_db,
):
    assert get_memory_by_id(
        9223372036854775807
    ) is None


@pytest.mark.parametrize(
    "invalid_id",
    [
        0,
        -1,
        True,
        False,
        "1",
        1.0,
        None,
        9223372036854775808,
    ],
)
def test_persistent_memory_invalid_id(invalid_id):
    with pytest.raises(
        ValueError,
        match="Memory ID must be",
    ):
        get_memory_by_id(invalid_id)


def test_persistent_memory_rejects_dictionary(
    persistent_memory_input,
):
    with pytest.raises(TypeError):
        store_verified_memory(
            persistent_memory_input.model_dump()
        )


def test_persistent_memory_revalidates_input(
    persistent_memory_input,
):
    invalid = persistent_memory_input.model_copy(
        update={"symptom_summary": ""}
    )

    with pytest.raises(ValueError):
        store_verified_memory(invalid)

    with database.get_read_only_connection() as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM incident_memories"
        ).fetchone()[0]

    assert count == 0


def test_persistent_memory_missing_source(
    persistent_memory_input,
):
    invalid = persistent_memory_input.model_copy(
        update={"incident_id": 999999}
    )

    with pytest.raises(
        ValueError,
        match="source incident does not exist",
    ):
        store_verified_memory(invalid)


def test_persistent_memory_service_mismatch(
    persistent_memory_input,
):
    invalid = persistent_memory_input.model_copy(
        update={"service_name": "network"}
    )

    with pytest.raises(
        ValueError,
        match="service does not match",
    ):
        store_verified_memory(invalid)


def test_persistent_memory_duplicate_rejection(
    persistent_memory_input,
    stored_episodic_memory,
):
    with pytest.raises(
        ValueError,
        match="active memory already exists",
    ):
        store_verified_memory(
            persistent_memory_input
        )

    assert get_memory_by_id(
        stored_episodic_memory.memory_id
    ) == stored_episodic_memory


def test_persistent_memory_reinitialization(
    stored_episodic_memory,
):
    database.init_db()

    assert get_memory_by_id(
        stored_episodic_memory.memory_id
    ) == stored_episodic_memory


def test_persistent_memory_cross_process(
    stored_episodic_memory,
):
    child_code = """
import sys
from pathlib import Path
from src import database
from src.memory import get_memory_by_id

database.DATABASE_PATH = Path(sys.argv[1])

memory = get_memory_by_id(int(sys.argv[2]))

assert memory is not None
print(memory.model_dump_json())
"""

    child = subprocess.run(
        [
            sys.executable,
            "-c",
            child_code,
            str(database.DATABASE_PATH),
            str(stored_episodic_memory.memory_id),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )

    restored = EpisodicMemory.model_validate_json(
        child.stdout.strip()
    )

    assert restored == stored_episodic_memory


def test_persistent_memory_concurrent_storage(
    persistent_memory_input,
):
    workers = 8
    barrier = Barrier(workers)

    def attempt_storage(_):
        barrier.wait(timeout=10)

        try:
            store_verified_memory(
                persistent_memory_input
            )

            return "stored"

        except ValueError as exc:
            assert "active memory already exists" in str(exc)

            return "duplicate"

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:
        results = list(
            executor.map(
                attempt_storage,
                range(workers),
            )
        )

    assert results.count("stored") == 1
    assert results.count("duplicate") == 7

    with database.get_read_only_connection() as connection:
        count = connection.execute(
            """
            SELECT COUNT(*)
            FROM incident_memories
            WHERE incident_id = ?
                AND status = 'active'
            """,
            (persistent_memory_input.incident_id,),
        ).fetchone()[0]

    assert count == 1


def test_persistent_memory_orphan_insert(
    stored_episodic_memory,
):
    with pytest.raises(
        sqlite3.IntegrityError,
        match="Memory source incident does not exist",
    ):
        with database.get_connection() as connection:
            connection.execute(
                """
                INSERT INTO incident_memories (
                    incident_id,
                    service_name,
                    symptom_summary,
                    verified_root_cause,
                    verified_resolution,
                    verification_evidence,
                    verified_by,
                    verified_at,
                    created_at,
                    expires_at,
                    status
                )
                SELECT
                    999999,
                    service_name,
                    symptom_summary,
                    verified_root_cause,
                    verified_resolution,
                    verification_evidence,
                    verified_by,
                    verified_at,
                    created_at,
                    expires_at,
                    status
                FROM incident_memories
                WHERE memory_id = ?
                """,
                (stored_episodic_memory.memory_id,),
            )


def test_persistent_memory_invalid_source_update(
    stored_episodic_memory,
):
    with pytest.raises(
        sqlite3.IntegrityError,
        match="Memory source incident does not exist",
    ):
        with database.get_connection() as connection:
            connection.execute(
                """
                UPDATE incident_memories
                SET incident_id = ?
                WHERE memory_id = ?
                """,
                (
                    999999,
                    stored_episodic_memory.memory_id,
                ),
            )

    assert get_memory_by_id(
        stored_episodic_memory.memory_id
    ) == stored_episodic_memory


def test_persistent_memory_source_identity_protection(
    stored_episodic_memory,
):
    with pytest.raises(
        sqlite3.IntegrityError,
        match="Cannot change incident ID",
    ):
        with database.get_connection() as connection:
            connection.execute(
                """
                UPDATE incidents
                SET id = ?
                WHERE id = ?
                """,
                (
                    999999,
                    stored_episodic_memory.incident_id,
                ),
            )

    assert database.get_incident_by_id(
        stored_episodic_memory.incident_id
    ) is not None


def test_persistent_memory_transaction_rollback(
    stored_episodic_memory,
):
    with pytest.raises(
        RuntimeError,
        match="Synthetic transaction failure",
    ):
        with database.get_connection() as connection:
            connection.execute(
                """
                UPDATE incident_memories
                SET status = 'revoked'
                WHERE memory_id = ?
                """,
                (stored_episodic_memory.memory_id,),
            )

            raise RuntimeError(
                "Synthetic transaction failure"
            )

    assert get_memory_by_id(
        stored_episodic_memory.memory_id
    ) == stored_episodic_memory


def test_persistent_memory_read_only_protection(
    stored_episodic_memory,
):
    with pytest.raises(
        sqlite3.OperationalError,
        match="readonly",
    ):
        with database.get_read_only_connection() as connection:
            connection.execute(
                """
                DELETE FROM incident_memories
                WHERE memory_id = ?
                """,
                (stored_episodic_memory.memory_id,),
            )

    assert get_memory_by_id(
        stored_episodic_memory.memory_id
    ) == stored_episodic_memory


def test_persistent_memory_cascading_deletion(
    stored_episodic_memory,
):
    assert database.delete_incident(
        stored_episodic_memory.incident_id
    )

    assert get_memory_by_id(
        stored_episodic_memory.memory_id
    ) is None


def test_persistent_memory_unrelated_record_preservation(
    persistent_memory_input,
    stored_episodic_memory,
):
    second_incident = database.create_incident(
        "Second database incident",
        "Synthetic unrelated failure",
        "medium",
        "database",
    )

    second_input = persistent_memory_input.model_copy(
        update={
            "incident_id": second_incident["id"]
        }
    )

    second_memory = store_verified_memory(
        second_input
    )

    assert database.delete_incident(
        stored_episodic_memory.incident_id
    )

    assert get_memory_by_id(
        stored_episodic_memory.memory_id
    ) is None

    assert get_memory_by_id(
        second_memory.memory_id
    ) == second_memory


def test_persistent_memory_unique_index_enforcement(
    stored_episodic_memory,
):
    with pytest.raises(
        sqlite3.IntegrityError,
        match="UNIQUE constraint failed",
    ):
        with database.get_connection() as connection:
            connection.execute(
                """
                INSERT INTO incident_memories (
                    incident_id,
                    service_name,
                    symptom_summary,
                    verified_root_cause,
                    verified_resolution,
                    verification_evidence,
                    verified_by,
                    verified_at,
                    created_at,
                    expires_at,
                    status
                )
                SELECT
                    incident_id,
                    service_name,
                    symptom_summary,
                    verified_root_cause,
                    verified_resolution,
                    verification_evidence,
                    verified_by,
                    verified_at,
                    created_at,
                    expires_at,
                    status
                FROM incident_memories
                WHERE memory_id = ?
                """,
                (stored_episodic_memory.memory_id,),
            )

# =========================================================
# Memory retrieval, relevance and ranking tests
# =========================================================

from src.memory import (
    get_eligible_memories,
    calculate_memory_relevance,
    retrieve_relevant_memories,
    MAX_MEMORY_CANDIDATES,
    MAX_WORKING_MEMORIES,
    MIN_MEMORY_RELEVANCE,
)


@pytest.fixture
def memory_factory(persistent_memory_db):
    """Create isolated synthetic historical memories."""

    def create(
        symptom,
        service="database",
        verified_at=None,
    ):
        incident = database.create_incident(
            symptom,
            symptom,
            "medium",
            service,
        )

        return store_verified_memory(
            VerifiedMemoryInput(
                incident_id=incident["id"],
                service_name=service,
                symptom_summary=symptom,
                verified_root_cause="Synthetic verified cause",
                verified_resolution="Synthetic resolution",
                verification_evidence="Synthetic evidence",
                verified_by="synthetic-reviewer",
                verified_at=(
                    verified_at
                    or datetime.now(timezone.utc)
                ),
            )
        )

    return create


@pytest.fixture
def retrieval_dataset(memory_factory):
    """Provide controlled relevance and lifecycle cases."""

    base_time = (
        datetime.now(timezone.utc)
        - timedelta(days=1)
    )

    query = "Database connection timeout"

    records = {
        "exact": memory_factory(
            query,
            verified_at=base_time - timedelta(hours=2),
        ),
        "strong": memory_factory(
            "Database connection timeout failure",
            verified_at=base_time,
        ),
        "partial_old": memory_factory(
            "Database connection limit exceeded",
            verified_at=base_time - timedelta(hours=1),
        ),
        "partial_new": memory_factory(
            "Database connection pool exhaustion",
            verified_at=base_time,
        ),
        "weak": memory_factory(
            "Database backup scheduling failure",
            verified_at=base_time,
        ),
        "unrelated": memory_factory(
            "Storage corruption",
            verified_at=base_time,
        ),
        "other_service": memory_factory(
            query,
            service="network",
            verified_at=base_time,
        ),
        "revoked": memory_factory(
            query,
            verified_at=base_time,
        ),
        "expired": memory_factory(
            query,
            verified_at=base_time,
        ),
        "expired_status": memory_factory(
            query,
            verified_at=base_time,
        ),
        "current": memory_factory(
            query,
            verified_at=base_time,
        ),
    }

    now = datetime.now(timezone.utc)

    with database.get_connection() as connection:
        connection.execute(
            """
            UPDATE incident_memories
            SET status = 'revoked'
            WHERE memory_id = ?
            """,
            (records["revoked"].memory_id,),
        )

        connection.execute(
            """
            UPDATE incident_memories
            SET status = 'expired'
            WHERE memory_id = ?
            """,
            (records["expired_status"].memory_id,),
        )

        connection.execute(
            """
            UPDATE incident_memories
            SET verified_at = ?,
                created_at = ?,
                expires_at = ?
            WHERE memory_id = ?
            """,
            (
                (now - timedelta(days=32)).isoformat(
                    timespec="microseconds"
                ),
                (now - timedelta(days=31)).isoformat(
                    timespec="microseconds"
                ),
                (now - timedelta(days=1)).isoformat(
                    timespec="microseconds"
                ),
                records["expired"].memory_id,
            ),
        )

    return {
        "query": query,
        "records": records,
        "current_id": records["current"].incident_id,
    }


# =========================================================
# Eligibility filtering
# =========================================================

def test_eligible_memory_exact_candidates(
    retrieval_dataset,
):
    records = retrieval_dataset["records"]

    candidates = get_eligible_memories(
        "database",
        retrieval_dataset["current_id"],
    )

    expected = {
        records[name].memory_id
        for name in (
            "exact",
            "strong",
            "partial_old",
            "partial_new",
            "weak",
            "unrelated",
        )
    }

    assert {
        memory.memory_id
        for memory in candidates
    } == expected

    assert isinstance(candidates, tuple)


@pytest.mark.parametrize(
    "excluded_record",
    [
        "other_service",
        "revoked",
        "expired",
        "expired_status",
        "current",
    ],
)
def test_eligible_memory_exclusion(
    retrieval_dataset,
    excluded_record,
):
    candidates = get_eligible_memories(
        "database",
        retrieval_dataset["current_id"],
    )

    excluded = retrieval_dataset["records"][
        excluded_record
    ]

    assert excluded.memory_id not in {
        memory.memory_id
        for memory in candidates
    }


def test_eligible_memory_recency_order(
    retrieval_dataset,
):
    candidates = get_eligible_memories(
        "database",
        retrieval_dataset["current_id"],
    )

    expected = tuple(
        sorted(
            candidates,
            key=lambda memory: (
                memory.verified_at,
                memory.memory_id,
            ),
            reverse=True,
        )
    )

    assert candidates == expected


def test_eligible_memory_custom_limit(
    retrieval_dataset,
):
    candidates = get_eligible_memories(
        "database",
        retrieval_dataset["current_id"],
    )

    limited = get_eligible_memories(
        "database",
        retrieval_dataset["current_id"],
        limit=2,
    )

    assert limited == candidates[:2]


def test_eligible_memory_empty_service(
    retrieval_dataset,
):
    assert get_eligible_memories(
        "unknown-service",
        retrieval_dataset["current_id"],
    ) == ()


def test_eligible_memory_service_whitespace(
    retrieval_dataset,
):
    current_id = retrieval_dataset["current_id"]

    assert get_eligible_memories(
        " database ",
        current_id,
    ) == get_eligible_memories(
        "database",
        current_id,
    )


def test_eligible_memory_case_sensitive_service(
    retrieval_dataset,
):
    assert get_eligible_memories(
        "DATABASE",
        retrieval_dataset["current_id"],
    ) == ()


@pytest.mark.parametrize(
    "invalid_service",
    ["", "   ", None, 123, True, "x" * 201],
)
def test_eligible_memory_invalid_service(
    invalid_service,
):
    with pytest.raises(ValueError):
        get_eligible_memories(
            invalid_service,
            1,
        )


@pytest.mark.parametrize(
    "invalid_id",
    [
        0, -1, True, False,
        "1", 1.0, None,
        9223372036854775808,
    ],
)
def test_eligible_memory_invalid_incident_id(
    invalid_id,
):
    with pytest.raises(ValueError):
        get_eligible_memories(
            "database",
            invalid_id,
        )


@pytest.mark.parametrize(
    "invalid_limit",
    [0, -1, 51, True, "3", 3.0, None],
)
def test_eligible_memory_invalid_limit(
    invalid_limit,
):
    with pytest.raises(ValueError):
        get_eligible_memories(
            "database",
            1,
            limit=invalid_limit,
        )


def test_eligible_memory_maximum_candidates(
    memory_factory,
):
    base_time = (
        datetime.now(timezone.utc)
        - timedelta(days=1)
    )

    memories = [
        memory_factory(
            f"Database connection timeout {index}",
            verified_at=base_time,
        )
        for index in range(55)
    ]

    current = database.create_incident(
        "Current incident",
        "Database timeout",
        "medium",
        "database",
    )

    candidates = get_eligible_memories(
        "database",
        current["id"],
    )

    assert len(candidates) == MAX_MEMORY_CANDIDATES
    assert len(candidates) == 50

    assert candidates == tuple(
        reversed(memories[-50:])
    )


# =========================================================
# Relevance scoring
# =========================================================

@pytest.mark.parametrize(
    "current,historical,expected",
    [
        (
            "Database connection timeout",
            "Database connection timeout",
            1.0,
        ),
        (
            "DATABASE CONNECTION TIMEOUT",
            "database connection timeout",
            1.0,
        ),
        (
            "Database, connection-timeout!",
            "Database connection timeout",
            1.0,
        ),
        (
            "The database is in timeout",
            "Database timeout",
            1.0,
        ),
        (
            "Database database timeout timeout",
            "Database timeout",
            1.0,
        ),
        (
            "Database connection timeout",
            "Database connection pool exhaustion",
            0.4,
        ),
        (
            "Database connection timeout",
            "Database backup scheduling failure",
            1 / 6,
        ),
        (
            "Database connection timeout",
            "Network DNS resolution failure",
            0.0,
        ),
        ("", "Database timeout", 0.0),
        ("Database timeout", "", 0.0),
        ("the is a", "Database timeout", 0.0),
        ("", "", 0.0),
        (
            "HTTP 401 authentication failure",
            "HTTP 401 authentication failure",
            1.0,
        ),
        (
            "HTTP 401 authentication failure",
            "HTTP 403 authentication failure",
            0.6,
        ),
    ],
)
def test_memory_relevance_scores(
    current,
    historical,
    expected,
):
    score = calculate_memory_relevance(
        current,
        historical,
    )

    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(expected)


@pytest.mark.parametrize(
    "invalid",
    [None, 123, True, [], {}],
)
@pytest.mark.parametrize(
    "position",
    ["current", "historical"],
)
def test_memory_relevance_invalid_input(
    invalid,
    position,
):
    if position == "current":
        arguments = (invalid, "Database timeout")
    else:
        arguments = ("Database timeout", invalid)

    with pytest.raises(TypeError):
        calculate_memory_relevance(*arguments)


def test_memory_relevance_symmetry():
    first = "Database connection timeout"
    second = "Database connection pool exhaustion"

    assert calculate_memory_relevance(
        first,
        second,
    ) == calculate_memory_relevance(
        second,
        first,
    )


def test_memory_relevance_threshold():
    query = "Database connection timeout"

    assert calculate_memory_relevance(
        query,
        "Database connection pool exhaustion",
    ) >= MIN_MEMORY_RELEVANCE

    assert calculate_memory_relevance(
        query,
        "Database backup scheduling failure",
    ) < MIN_MEMORY_RELEVANCE


# =========================================================
# Ranking and top-K selection
# =========================================================

def test_relevant_memory_exact_ranking(
    retrieval_dataset,
):
    records = retrieval_dataset["records"]

    results = retrieve_relevant_memories(
        retrieval_dataset["query"],
        "database",
        retrieval_dataset["current_id"],
    )

    assert results == (
        records["exact"],
        records["strong"],
        records["partial_new"],
    )

    assert len(results) == MAX_WORKING_MEMORIES


@pytest.mark.parametrize("top_k", [1, 2, 3])
def test_relevant_memory_custom_top_k(
    retrieval_dataset,
    top_k,
):
    records = retrieval_dataset["records"]

    results = retrieve_relevant_memories(
        retrieval_dataset["query"],
        "database",
        retrieval_dataset["current_id"],
        top_k=top_k,
    )

    expected = (
        records["exact"],
        records["strong"],
        records["partial_new"],
    )

    assert results == expected[:top_k]


@pytest.mark.parametrize(
    "excluded_record",
    [
        "partial_old",
        "weak",
        "unrelated",
        "other_service",
        "revoked",
        "expired",
        "expired_status",
        "current",
    ],
)
def test_relevant_memory_exclusion(
    retrieval_dataset,
    excluded_record,
):
    results = retrieve_relevant_memories(
        retrieval_dataset["query"],
        "database",
        retrieval_dataset["current_id"],
    )

    excluded = retrieval_dataset["records"][
        excluded_record
    ]

    assert excluded.memory_id not in {
        memory.memory_id
        for memory in results
    }


def test_relevant_memory_no_match(
    retrieval_dataset,
):
    assert retrieve_relevant_memories(
        "Chocolate cake recipe",
        "database",
        retrieval_dataset["current_id"],
    ) == ()


def test_relevant_memory_no_candidates(
    retrieval_dataset,
):
    assert retrieve_relevant_memories(
        retrieval_dataset["query"],
        "unknown-service",
        retrieval_dataset["current_id"],
    ) == ()


def test_relevant_memory_deterministic(
    retrieval_dataset,
):
    arguments = (
        retrieval_dataset["query"],
        "database",
        retrieval_dataset["current_id"],
    )

    first = retrieve_relevant_memories(*arguments)

    for _ in range(5):
        assert retrieve_relevant_memories(
            *arguments
        ) == first


def test_relevant_memory_immutable_results(
    retrieval_dataset,
):
    results = retrieve_relevant_memories(
        retrieval_dataset["query"],
        "database",
        retrieval_dataset["current_id"],
    )

    assert isinstance(results, tuple)


@pytest.mark.parametrize(
    "invalid_top_k",
    [0, -1, 4, True, False, "3", 3.0, None],
)
def test_relevant_memory_invalid_top_k(
    invalid_top_k,
):
    with pytest.raises(ValueError):
        retrieve_relevant_memories(
            "Database timeout",
            "database",
            1,
            top_k=invalid_top_k,
        )


@pytest.mark.parametrize(
    "invalid_query",
    ["", "   ", None, 123, True, "x" * 10001],
)
def test_relevant_memory_invalid_query(
    invalid_query,
):
    with pytest.raises(ValueError):
        retrieve_relevant_memories(
            invalid_query,
            "database",
            1,
        )


def test_relevant_memory_id_tie_breaker(
    memory_factory,
):
    verified_at = (
        datetime.now(timezone.utc)
        - timedelta(days=1)
    )

    query = "Database connection timeout"

    first = memory_factory(
        query,
        verified_at=verified_at,
    )

    second = memory_factory(
        query,
        verified_at=verified_at,
    )

    current = database.create_incident(
        query,
        query,
        "medium",
        "database",
    )

    results = retrieve_relevant_memories(
        query,
        "database",
        current["id"],
    )

    assert results == (second, first)


def test_relevant_memory_no_weak_padding(
    memory_factory,
):
    strong = memory_factory(
        "Database connection timeout"
    )

    memory_factory(
        "Database backup scheduling failure"
    )

    current = database.create_incident(
        "Database connection timeout",
        "Database connection timeout",
        "medium",
        "database",
    )

    results = retrieve_relevant_memories(
        "Database connection timeout",
        "database",
        current["id"],
    )

    assert results == (strong,)


def test_relevant_memory_threshold_boundary(
    memory_factory,
):
    query = "alpha beta gamma"

    boundary = memory_factory(
        "alpha beta gamma delta epsilon "
        "zeta eta theta iota kappa"
    )

    below = memory_factory(
        "alpha beta gamma delta epsilon "
        "zeta eta theta iota kappa lambda"
    )

    current = database.create_incident(
        query,
        query,
        "medium",
        "database",
    )

    assert calculate_memory_relevance(
        query,
        boundary.symptom_summary,
    ) == pytest.approx(0.30)

    assert calculate_memory_relevance(
        query,
        below.symptom_summary,
    ) < MIN_MEMORY_RELEVANCE

    results = retrieve_relevant_memories(
        query,
        "database",
        current["id"],
    )

    assert results == (boundary,)


def test_relevant_memory_database_unchanged(
    retrieval_dataset,
):
    with database.get_read_only_connection() as connection:
        before = [
            dict(row)
            for row in connection.execute(
                """
                SELECT *
                FROM incident_memories
                ORDER BY memory_id
                """
            )
        ]

    retrieve_relevant_memories(
        retrieval_dataset["query"],
        "database",
        retrieval_dataset["current_id"],
    )

    with database.get_read_only_connection() as connection:
        after = [
            dict(row)
            for row in connection.execute(
                """
                SELECT *
                FROM incident_memories
                ORDER BY memory_id
                """
            )
        ]

    assert before == after

# =========================================================
# Domain-aware memory retrieval tests
# =========================================================

from src.memory import (
    are_memories_compatible,
    normalize_memory_text,
)


# =========================================================
# Domain compatibility tests
# =========================================================

@pytest.mark.parametrize(
    "current,historical,service,expected",
    [
        (
            "HTTP 401 authentication failure",
            "HTTP 403 authentication failure",
            "authentication",
            False,
        ),
        (
            "HTTP 403 authentication failure",
            "HTTP 401 authentication failure",
            "authentication",
            False,
        ),
        (
            "HTTP 401 authentication failure",
            "HTTP 401 request rejected",
            "authentication",
            True,
        ),
        (
            "http 401 failure",
            "HTTP 401 failure",
            "authentication",
            True,
        ),
        (
            "HTTP status 401",
            "Status code: 403",
            "authentication",
            False,
        ),
        (
            "HTTP 401 failure",
            "Authentication failure",
            "authentication",
            True,
        ),
        (
            "Authentication failure",
            "HTTP 401 failure",
            "authentication",
            True,
        ),
        (
            "HTTP 401 and HTTP 403 failures",
            "HTTP 403 failure",
            "authentication",
            True,
        ),
        (
            "HTTP 401 and HTTP 403 failures",
            "HTTP 500 failure",
            "authentication",
            False,
        ),
        (
            "Processed 401 requests",
            "Processed 403 requests",
            "application",
            True,
        ),
        (
            "CPU utilization high",
            "Memory utilization high",
            "infrastructure",
            False,
        ),
        (
            "Memory utilization high",
            "CPU utilization high",
            "infrastructure",
            False,
        ),
        (
            "CPU utilization high",
            "Disk utilization high",
            "infrastructure",
            False,
        ),
        (
            "CPU utilization high",
            "Processor utilization high",
            "infrastructure",
            True,
        ),
        (
            "RAM utilization high",
            "Memory utilization high",
            "infrastructure",
            True,
        ),
        (
            "CPU and memory utilization high",
            "Memory utilization high",
            "infrastructure",
            True,
        ),
        (
            "CPU utilization high",
            "System performance degraded",
            "infrastructure",
            True,
        ),
        (
            "CPU utilization high",
            "Memory utilization high",
            "application",
            True,
        ),
        (
            "Database connection timeout",
            "Database connection pool exhaustion",
            "database",
            True,
        ),
        (
            "Hostname lookup unsuccessful",
            "DNS resolution failure",
            "network",
            True,
        ),
        (
            "HTTP 502 gateway failure",
            "HTTP 504 gateway failure",
            "application",
            False,
        ),
        (
            "HTTP 503 service unavailable",
            "HTTP 503 service unavailable",
            "application",
            True,
        ),
        (
            "Disk utilization high",
            "Filesystem utilization high",
            "infrastructure",
            True,
        ),
        (
            "RAM utilization high",
            "Disk utilization high",
            "infrastructure",
            False,
        ),
    ],
)
def test_domain_memory_compatibility(
    current,
    historical,
    service,
    expected,
):
    assert are_memories_compatible(
        current,
        historical,
        service,
    ) is expected


@pytest.mark.parametrize(
    "arguments",
    [
        (None, "HTTP 401", "authentication"),
        ("HTTP 401", None, "authentication"),
        ("HTTP 401", "HTTP 403", None),
        (123, "HTTP 401", "authentication"),
        ("HTTP 401", True, "authentication"),
        ("HTTP 401", "HTTP 403", []),
    ],
)
def test_domain_compatibility_invalid_inputs(
    arguments,
):
    with pytest.raises(TypeError):
        are_memories_compatible(*arguments)


# =========================================================
# Technical synonym normalization tests
# =========================================================

@pytest.mark.parametrize(
    "original,expected",
    [
        (
            "Hostname lookup unsuccessful",
            "dns resolution failure",
        ),
        (
            "DNS lookup failed",
            "dns resolution failure",
        ),
        (
            "Name resolution failure",
            "dns resolution failure",
        ),
        (
            "Database connection timeouts",
            "database connection timeout",
        ),
        (
            "Processor utilization high",
            "cpu utilization high",
        ),
        (
            "RAM utilization high",
            "memory utilization high",
        ),
        (
            "CPU utilisation high",
            "cpu utilization high",
        ),
        (
            "HOSTNAME LOOKUP UNSUCCESSFUL",
            "dns resolution failure",
        ),
        (
            "Hostname-lookup failed",
            "dns resolution failure",
        ),
        (
            "HTTP 401 authentication failed",
            "http 401 authentication failure",
        ),
        (
            "Program processing",
            "program processing",
        ),
        (
            "Database backup scheduling",
            "database backup scheduling",
        ),
        ("", ""),
        (
            "DNS lookup not failed",
            "dns resolution not failure",
        ),
        (
            "HTTP 503 service unavailable",
            "http 503 service unavailable",
        ),
        (
            "Processor and RAM utilisation high",
            "cpu and memory utilization high",
        ),
    ],
)
def test_domain_memory_normalization(
    original,
    expected,
):
    normalized = normalize_memory_text(original)

    assert normalized == expected

    # Repeated normalization must not alter the result.
    assert normalize_memory_text(
        normalized
    ) == normalized


@pytest.mark.parametrize(
    "invalid",
    [None, 123, True, [], {}],
)
def test_domain_normalization_invalid_input(
    invalid,
):
    with pytest.raises(TypeError):
        normalize_memory_text(invalid)


# =========================================================
# Improved relevance scoring tests
# =========================================================

@pytest.mark.parametrize(
    "current,historical,expected",
    [
        (
            "Hostname lookup unsuccessful",
            "DNS resolution failure",
            1.0,
        ),
        (
            "DNS lookup failed",
            "DNS resolution failure",
            1.0,
        ),
        (
            "Database connection timeouts",
            "Database connection timeout",
            1.0,
        ),
        (
            "Processor utilisation high",
            "CPU utilization high",
            1.0,
        ),
        (
            "RAM utilization high",
            "Memory utilization high",
            1.0,
        ),
        (
            "Database connection timeout",
            "Database connection pool exhaustion",
            0.4,
        ),
        (
            "Chocolate cake recipe",
            "DNS resolution failure",
            0.0,
        ),
        (
            "HTTP 503 request failed",
            "HTTP 503 request failure",
            1.0,
        ),
        (
            "Name resolution unsuccessful",
            "DNS lookup failed",
            1.0,
        ),
    ],
)
def test_domain_normalized_relevance(
    current,
    historical,
    expected,
):
    assert calculate_memory_relevance(
        current,
        historical,
    ) == pytest.approx(expected)


# =========================================================
# Integrated domain-aware retrieval tests
# =========================================================

@pytest.mark.parametrize(
    "query,relevant,irrelevant,service",
    [
        (
            "HTTP 401 authentication failure",
            "HTTP 401 authentication failure",
            "HTTP 403 authentication failure",
            "authentication",
        ),
        (
            "HTTP 403 authentication failure",
            "HTTP 403 authentication failure",
            "HTTP 401 authentication failure",
            "authentication",
        ),
        (
            "CPU utilization high",
            "CPU utilization high",
            "Memory utilization high",
            "infrastructure",
        ),
        (
            "Processor utilisation high",
            "CPU utilization high",
            "RAM utilization high",
            "infrastructure",
        ),
        (
            "Hostname lookup unsuccessful",
            "DNS resolution failure",
            "Network packet loss",
            "network",
        ),
        (
            "DNS lookup failed",
            "DNS resolution failure",
            "Network packet loss",
            "network",
        ),
        (
            "RAM utilization high",
            "Memory utilization high",
            "Disk utilization high",
            "infrastructure",
        ),
        (
            "HTTP 502 gateway failure",
            "HTTP 502 gateway failure",
            "HTTP 504 gateway failure",
            "application",
        ),
    ],
)
def test_domain_aware_persistent_retrieval(
    memory_factory,
    query,
    relevant,
    irrelevant,
    service,
):
    expected = memory_factory(
        relevant,
        service=service,
    )

    excluded = memory_factory(
        irrelevant,
        service=service,
    )

    current = database.create_incident(
        query,
        query,
        "medium",
        service,
    )

    results = retrieve_relevant_memories(
        query,
        service,
        current["id"],
    )

    assert results == (expected,)
    assert excluded not in results


def test_domain_retrieval_preserves_original_text(
    memory_factory,
):
    historical = memory_factory(
        "Hostname lookup unsuccessful",
        service="network",
    )

    current = database.create_incident(
        "DNS resolution failure",
        "DNS resolution failure",
        "medium",
        "network",
    )

    results = retrieve_relevant_memories(
        "DNS resolution failure",
        "network",
        current["id"],
    )

    assert results == (historical,)

    assert results[0].symptom_summary == (
        "Hostname lookup unsuccessful"
    )

    stored = get_memory_by_id(
        historical.memory_id
    )

    assert stored == historical


def test_domain_retrieval_rejects_all_conflicts(
    memory_factory,
):
    memory_factory(
        "HTTP 401 authentication failure",
        service="authentication",
    )

    memory_factory(
        "HTTP 403 authentication failure",
        service="authentication",
    )

    current = database.create_incident(
        "HTTP 500 authentication failure",
        "HTTP 500 authentication failure",
        "medium",
        "authentication",
    )

    assert retrieve_relevant_memories(
        "HTTP 500 authentication failure",
        "authentication",
        current["id"],
    ) == ()


def test_domain_retrieval_preserves_database_matches(
    memory_factory,
):
    exact = memory_factory(
        "Database connection timeout"
    )

    partial = memory_factory(
        "Database connection pool exhaustion"
    )

    current = database.create_incident(
        "Database connection timeouts",
        "Database connection timeouts",
        "medium",
        "database",
    )

    results = retrieve_relevant_memories(
        "Database connection timeouts",
        "database",
        current["id"],
    )

    assert results == (exact, partial)


def test_domain_retrieval_unsupported_query(
    memory_factory,
):
    memory_factory(
        "DNS resolution failure",
        service="network",
    )

    current = database.create_incident(
        "Chocolate cake recipe",
        "Chocolate cake recipe",
        "medium",
        "network",
    )

    assert retrieve_relevant_memories(
        "Chocolate cake recipe",
        "network",
        current["id"],
    ) == ()

# =========================================================
# Negation-aware memory retrieval regression tests
# =========================================================

from src.memory import (
    _extract_resource_conditions,
    has_resource_condition_conflict,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "CPU utilization critical",
            {"cpu": {"critical"}},
        ),
        (
            "CPU utilization is not critical",
            {"cpu": {"not_critical"}},
        ),
        (
            "CPU and memory utilization critical",
            {
                "cpu": {"critical"},
                "memory": {"critical"},
            },
        ),
        (
            "CPU, memory and disk usage high",
            {
                "cpu": {"high"},
                "memory": {"high"},
                "disk": {"high"},
            },
        ),
        (
            "CPU, memory, and disk usage high",
            {
                "cpu": {"high"},
                "memory": {"high"},
                "disk": {"high"},
            },
        ),
        (
            "CPU and memory utilization are not critical",
            {
                "cpu": {"not_critical"},
                "memory": {"not_critical"},
            },
        ),
        (
            "Processor and RAM utilisation high",
            {
                "cpu": {"high"},
                "memory": {"high"},
            },
        ),
        (
            "CPU and filesystem usage elevated",
            {
                "cpu": {"elevated"},
                "disk": {"elevated"},
            },
        ),
        (
            "CPU utilization not critical but "
            "memory utilization critical",
            {
                "cpu": {"not_critical"},
                "memory": {"critical"},
            },
        ),
        (
            "CPU utilization was critical "
            "but CPU utilization is normal",
            {
                "cpu": {"critical", "normal"},
            },
        ),
        (
            "CPU and memory performance degraded",
            {},
        ),
        (
            "CPU UTILIZATION IS NOT HIGH",
            {"cpu": {"not_high"}},
        ),
        (
            "RAM usage remains normal",
            {"memory": {"normal"}},
        ),
        (
            "CPU and disk usage remain elevated",
            {
                "cpu": {"elevated"},
                "disk": {"elevated"},
            },
        ),
        (
            "Database is not responding",
            {},
        ),
        ("", {}),
    ],
)
def test_negation_resource_condition_extraction(
    text,
    expected,
):
    assert _extract_resource_conditions(
        text
    ) == expected


@pytest.mark.parametrize(
    "current,historical,expected",
    [
        (
            "CPU utilization is not critical",
            "CPU utilization critical",
            True,
        ),
        (
            "CPU utilization critical",
            "CPU utilization is not critical",
            True,
        ),
        (
            "CPU utilization is normal",
            "CPU utilization critical",
            True,
        ),
        (
            "Memory usage is normal",
            "Memory usage high",
            True,
        ),
        (
            "Disk usage is normal",
            "Disk usage elevated",
            True,
        ),
        (
            "CPU utilization high",
            "CPU utilization normal",
            True,
        ),
        (
            "CPU utilization critical",
            "CPU utilization critical",
            False,
        ),
        (
            "CPU utilization not critical",
            "CPU utilization is not critical",
            False,
        ),
        (
            "CPU utilization high",
            "CPU utilization critical",
            False,
        ),
        (
            "CPU utilization not critical",
            "CPU utilization high",
            False,
        ),
        (
            "CPU utilization not critical",
            "Memory utilization critical",
            False,
        ),
        (
            "Processor utilisation is not critical",
            "CPU utilization critical",
            True,
        ),
        (
            "RAM usage is normal",
            "Memory usage high",
            True,
        ),
        (
            "Filesystem usage not high",
            "Disk usage high",
            True,
        ),
        (
            "CPU utilization not critical but "
            "memory utilization critical",
            "Memory utilization critical",
            False,
        ),
        (
            "CPU utilization not critical but "
            "memory utilization critical",
            "CPU utilization critical",
            True,
        ),
        (
            "Database is not responding",
            "Database connection failure",
            False,
        ),
        (
            "CPU performance degraded",
            "CPU utilization critical",
            False,
        ),
        (
            "CPU utilization was critical "
            "but CPU utilization is normal",
            "CPU utilization critical",
            False,
        ),
        (
            "CPU utilization is not critical",
            "CPU and memory utilization critical",
            True,
        ),
        (
            "CPU and memory utilization critical",
            "CPU utilization is not critical",
            True,
        ),
        (
            "CPU and memory utilization are normal",
            "Memory utilization critical",
            True,
        ),
        (
            "CPU and memory utilization critical",
            "CPU utilization critical",
            False,
        ),
        (
            "CPU and memory utilization high",
            "CPU utilization critical",
            False,
        ),
        (
            "CPU and memory utilization not critical",
            "CPU utilization high",
            False,
        ),
        (
            "CPU, memory and disk usage not high",
            "Disk usage high",
            True,
        ),
        (
            "CPU utilization is not normal",
            "CPU utilization normal",
            True,
        ),
        (
            "CPU utilization is not critical and "
            "all resource metrics are normal",
            "CPU and memory utilization critical",
            True,
        ),
    ],
)
def test_negation_resource_condition_conflicts(
    current,
    historical,
    expected,
):
    assert has_resource_condition_conflict(
        current,
        historical,
    ) is expected


@pytest.mark.parametrize(
    "arguments",
    [
        (None, "CPU utilization high"),
        ("CPU utilization high", None),
        (123, "CPU utilization high"),
        ("CPU utilization high", True),
        ([], "CPU utilization high"),
        ("CPU utilization high", {}),
    ],
)
def test_negation_invalid_inputs(arguments):
    with pytest.raises(TypeError):
        has_resource_condition_conflict(
            *arguments
        )


@pytest.mark.parametrize(
    "current,historical,service,expected",
    [
        (
            "CPU utilization is not critical",
            "CPU utilization critical",
            "infrastructure",
            False,
        ),
        (
            "CPU utilization is not critical",
            "CPU and memory utilization critical",
            "infrastructure",
            False,
        ),
        (
            "CPU utilization is normal",
            "CPU utilization high",
            "infrastructure",
            False,
        ),
        (
            "CPU utilization critical",
            "CPU and memory utilization critical",
            "infrastructure",
            True,
        ),
        (
            "Database is not responding",
            "Database connection failure",
            "database",
            True,
        ),
        (
            "HTTP 401 authentication failure",
            "HTTP 403 authentication failure",
            "authentication",
            False,
        ),
        (
            "CPU utilization not critical but "
            "memory utilization critical",
            "Memory utilization critical",
            "infrastructure",
            True,
        ),
        (
            "CPU utilization is not critical",
            "CPU utilization critical",
            "application",
            True,
        ),
    ],
)
def test_negation_domain_compatibility(
    current,
    historical,
    service,
    expected,
):
    assert are_memories_compatible(
        current,
        historical,
        service,
    ) is expected


# =========================================================
# Persistent negation-aware retrieval tests
# =========================================================

@pytest.mark.parametrize(
    "query,expected_labels",
    [
        (
            "CPU utilization is not critical and "
            "all resource metrics are normal",
            set(),
        ),
        (
            "CPU utilization is normal",
            set(),
        ),
        (
            "CPU utilization critical",
            {"cpu", "combined"},
        ),
        (
            "RAM utilisation critical",
            {"memory", "combined"},
        ),
        (
            "CPU and RAM utilization critical",
            {"cpu", "memory", "combined"},
        ),
        (
            "CPU and memory utilization are not critical",
            set(),
        ),
        (
            "Filesystem utilization critical",
            {"disk"},
        ),
        (
            "CPU utilization not critical but "
            "memory utilization critical",
            {"memory"},
        ),
        (
            "CPU, memory and disk utilization are normal",
            set(),
        ),
        (
            "Processor utilization is not critical",
            set(),
        ),
    ],
)
def test_negation_persistent_memory_retrieval(
    memory_factory,
    query,
    expected_labels,
):
    records = {
        "cpu": memory_factory(
            "CPU utilization critical",
            service="infrastructure",
        ),
        "memory": memory_factory(
            "Memory utilization critical",
            service="infrastructure",
        ),
        "disk": memory_factory(
            "Disk utilization critical",
            service="infrastructure",
        ),
        "combined": memory_factory(
            "CPU and memory utilization critical",
            service="infrastructure",
        ),
    }

    current = database.create_incident(
        query,
        query,
        "medium",
        "infrastructure",
    )

    results = retrieve_relevant_memories(
        query,
        "infrastructure",
        current["id"],
    )

    expected_ids = {
        records[label].memory_id
        for label in expected_labels
    }

    actual_ids = {
        memory.memory_id
        for memory in results
    }

    assert actual_ids == expected_ids


def test_negation_preserves_genuine_failure_retrieval(
    memory_factory,
):
    historical = memory_factory(
        "Database server is not responding",
        service="database",
    )

    current = database.create_incident(
        "Database server is not responding",
        "Database server is not responding",
        "medium",
        "database",
    )

    results = retrieve_relevant_memories(
        "Database server is not responding",
        "database",
        current["id"],
    )

    assert results == (historical,)


def test_negation_retrieval_does_not_modify_memory(
    memory_factory,
):
    historical = memory_factory(
        "CPU and memory utilization critical",
        service="infrastructure",
    )

    current = database.create_incident(
        "CPU utilization is not critical",
        "CPU utilization is not critical",
        "medium",
        "infrastructure",
    )

    results = retrieve_relevant_memories(
        "CPU utilization is not critical",
        "infrastructure",
        current["id"],
    )

    assert results == ()

    stored = get_memory_by_id(
        historical.memory_id
    )

    assert stored == historical
    assert stored.status == "active"
