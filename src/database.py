
import sqlite3
from pathlib import Path
from contextlib import contextmanager
import time
import uuid


# Store the database in the project's data folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = DATA_DIR / "incidents.db"


@contextmanager
def get_connection():
    """Provide a standard read-write database connection."""

    connection = sqlite3.connect(str(DATABASE_PATH))
    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


@contextmanager
def get_read_only_connection():
    """Provide a read-only connection to an existing database."""

    database_uri = (
        Path(DATABASE_PATH).resolve().as_uri()
        + "?mode=ro"
    )

    connection = sqlite3.connect(
        database_uri,
        uri=True,
    )

    try:
        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA query_only = ON"
        )

        yield connection

    finally:
        connection.close()


def init_db():
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                severity TEXT NOT NULL,
                service_name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open'
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS approval_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                incident_id INTEGER NOT NULL,
                proposed_action TEXT NOT NULL,
                workflow_thread_id TEXT,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN (
                        'pending',
                        'approved',
                        'rejected',
                        'changes_requested'
                    )),
                reviewer_id TEXT,
                decision_note TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                decided_at TEXT
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS approval_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                approval_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                actor_id TEXT,
                details TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # Durable decision claim.
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS approval_decision_claims (
                approval_id INTEGER PRIMARY KEY,
                decision TEXT NOT NULL CHECK (
                    decision IN (
                        'approved',
                        'rejected',
                        'changes_requested'
                    )
                ),
                reviewer_id TEXT NOT NULL,
                decision_note TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'claimed' CHECK (
                    state IN (
                        'claimed',
                        'workflow_resumed',
                        'completed'
                    )
                ),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (approval_id)
                    REFERENCES approval_requests(id)
            )
            """
        )

        # Add resume-lease columns to existing databases safely.
        existing_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(approval_decision_claims)"
            ).fetchall()
        }

        if "resume_owner" not in existing_columns:
            connection.execute(
                """
                ALTER TABLE approval_decision_claims
                ADD COLUMN resume_owner TEXT
                """
            )

        if "resume_lease_expires_at" not in existing_columns:
            connection.execute(
                """
                ALTER TABLE approval_decision_claims
                ADD COLUMN resume_lease_expires_at REAL
                """
            )

        # -----------------------------------------------
        # Persistent episodic memory
        # -----------------------------------------------

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS incident_memories (
                memory_id INTEGER PRIMARY KEY AUTOINCREMENT,

                incident_id INTEGER NOT NULL
                    CHECK (incident_id > 0),

                service_name TEXT NOT NULL
                    CHECK (
                        length(trim(service_name))
                        BETWEEN 1 AND 200
                    ),

                symptom_summary TEXT NOT NULL
                    CHECK (
                        length(trim(symptom_summary))
                        BETWEEN 1 AND 2000
                    ),

                verified_root_cause TEXT NOT NULL
                    CHECK (
                        length(trim(verified_root_cause))
                        BETWEEN 1 AND 2000
                    ),

                verified_resolution TEXT NOT NULL
                    CHECK (
                        length(trim(verified_resolution))
                        BETWEEN 1 AND 3000
                    ),

                verification_evidence TEXT NOT NULL
                    CHECK (
                        length(trim(verification_evidence))
                        BETWEEN 1 AND 3000
                    ),

                verified_by TEXT NOT NULL
                    CHECK (
                        length(trim(verified_by))
                        BETWEEN 1 AND 200
                    ),

                verified_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,

                status TEXT NOT NULL DEFAULT 'active'
                    CHECK (
                        status IN (
                            'active',
                            'revoked',
                            'expired'
                        )
                    ),

                FOREIGN KEY (incident_id)
                    REFERENCES incidents(id)
                    ON DELETE CASCADE
            )
            """
        )

        # Prevent multiple active memories for one incident.
        connection.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS
                idx_incident_memories_active_incident
            ON incident_memories (incident_id)
            WHERE status = 'active'
            """
        )

        # Support service-specific memory retrieval.
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
                idx_incident_memories_service_status
            ON incident_memories (
                service_name,
                status,
                expires_at
            )
            """
        )

        # Support source incident lookup and deletion.
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
                idx_incident_memories_incident
            ON incident_memories (incident_id)
            """
        )

        # Reject memory insertion for nonexistent incidents.
        connection.execute(
            """
            CREATE TRIGGER IF NOT EXISTS
                trg_incident_memory_validate_insert
            BEFORE INSERT ON incident_memories
            FOR EACH ROW
            WHEN NOT EXISTS (
                SELECT 1
                FROM incidents
                WHERE id = NEW.incident_id
            )
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'Memory source incident does not exist'
                );
            END
            """
        )

        # Prevent reassignment to a nonexistent incident.
        connection.execute(
            """
            CREATE TRIGGER IF NOT EXISTS
                trg_incident_memory_validate_update
            BEFORE UPDATE OF incident_id
            ON incident_memories
            FOR EACH ROW
            WHEN NOT EXISTS (
                SELECT 1
                FROM incidents
                WHERE id = NEW.incident_id
            )
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'Memory source incident does not exist'
                );
            END
            """
        )

        # Delete associated memories when an incident is deleted.
        connection.execute(
            """
            CREATE TRIGGER IF NOT EXISTS
                trg_incident_memory_delete
            AFTER DELETE ON incidents
            FOR EACH ROW
            BEGIN
                DELETE FROM incident_memories
                WHERE incident_id = OLD.id;
            END
            """
        )

        # Prevent source identity changes from orphaning memories.
        connection.execute(
            """
            CREATE TRIGGER IF NOT EXISTS
                trg_incident_memory_protect_source_id
            BEFORE UPDATE OF id ON incidents
            FOR EACH ROW
            WHEN NEW.id != OLD.id
                AND EXISTS (
                    SELECT 1
                    FROM incident_memories
                    WHERE incident_id = OLD.id
                )
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'Cannot change incident ID with existing memories'
                );
            END
            """
        )


def create_incident(title, description, severity, service_name):
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO incidents
                (title, description, severity, service_name, status)
            VALUES (?, ?, ?, ?, ?)
            """,
            (title, description, severity, service_name, "open"),
        )
        incident_id = cursor.lastrowid
        row = connection.execute(
            "SELECT * FROM incidents WHERE id = ?",
            (incident_id,),
        ).fetchone()

        return dict(row)




def get_all_incidents():
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT * FROM incidents ORDER BY id"
        ).fetchall()

        return [dict(row) for row in rows]


def get_incidents_page(limit: int = 20, offset: int = 0):
    """Retrieve a bounded page of incident records."""

    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError(
            "Limit must be an integer between 1 and 100"
        )

    if type(offset) is not int or not 0 <= offset <= 1_000_000:
        raise ValueError(
            "Offset must be an integer between 0 and 1000000"
        )

    with get_read_only_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, title, description, severity,
                   service_name, status
            FROM incidents
            ORDER BY id
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()

        return [dict(row) for row in rows]


def get_incident_by_id(incident_id):
    """Retrieve an incident using a read-only connection."""

    with get_read_only_connection() as connection:
        row = connection.execute(
            "SELECT * FROM incidents WHERE id = ?",
            (incident_id,),
        ).fetchone()

        if row is None:
            return None

        return dict(row)


def delete_incident(incident_id):
    with get_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM incidents WHERE id = ?",
            (incident_id,),
        )

        return cursor.rowcount > 0


def update_incident_status(incident_id, status):
    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE incidents
            SET status = ?
            WHERE id = ?
            """,
            (status, incident_id),
        )

        if cursor.rowcount == 0:
            return None

        row = connection.execute(
            "SELECT * FROM incidents WHERE id = ?",
            (incident_id,),
        ).fetchone()

        return dict(row)

def create_approval_request(
    incident_id: int,
    proposed_action: str,
    workflow_thread_id: str | None = None,
) -> dict | None:
    """Create a pending approval request for an existing incident."""
    action = proposed_action.strip()

    if not action:
        raise ValueError("Proposed action cannot be empty.")

    with get_connection() as connection:
        incident = connection.execute(
            "SELECT id FROM incidents WHERE id = ?",
            (incident_id,),
        ).fetchone()

        if incident is None:
            return None

        cursor = connection.execute(
            """
            INSERT INTO approval_requests (
                incident_id,
                proposed_action,
                workflow_thread_id
            )
            VALUES (?, ?, ?)
            """,
            (incident_id, action, workflow_thread_id),
        )

        approval_id = cursor.lastrowid

        connection.execute(
            """
            INSERT INTO approval_audit_log (
                approval_id, event_type, details
            )
            VALUES (?, ?, ?)
            """,
            (
                approval_id,
                "created",
                "Approval request created.",
            ),
        )

        row = connection.execute(
            "SELECT * FROM approval_requests WHERE id = ?",
            (approval_id,),
        ).fetchone()

        return dict(row)


def get_approval_request(approval_id: int) -> dict | None:
    """Retrieve an approval request by its ID."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM approval_requests WHERE id = ?",
            (approval_id,),
        ).fetchone()

        return dict(row) if row is not None else None



def claim_approval_decision(
    approval_id: int,
    decision: str,
    reviewer_id: str,
    decision_note: str = "",
) -> dict:
    """Atomically claim a decision. Outcomes: created, existing, conflict, missing."""
    if decision not in {"approved", "rejected", "changes_requested"}:
        raise ValueError("Unsupported approval decision.")
    reviewer = reviewer_id.strip()
    if not reviewer:
        raise ValueError("Reviewer ID cannot be empty.")
    note = decision_note or ""

    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        approval = connection.execute(
            "SELECT status FROM approval_requests WHERE id = ?", (approval_id,)
        ).fetchone()
        if approval is None:
            return {"outcome": "missing", "claim": None}

        existing = connection.execute(
            "SELECT * FROM approval_decision_claims WHERE approval_id = ?",
            (approval_id,),
        ).fetchone()
        if existing is not None:
            claim = dict(existing)
            same = (
                claim["decision"] == decision
                and claim["reviewer_id"] == reviewer
                and claim["decision_note"] == note
            )
            return {"outcome": "existing" if same else "conflict", "claim": claim}

        if approval["status"] != "pending":
            return {"outcome": "conflict", "claim": None}

        connection.execute(
            """
            INSERT INTO approval_decision_claims
                (approval_id, decision, reviewer_id, decision_note)
            VALUES (?, ?, ?, ?)
            """,
            (approval_id, decision, reviewer, note),
        )
        row = connection.execute(
            "SELECT * FROM approval_decision_claims WHERE approval_id = ?",
            (approval_id,),
        ).fetchone()
        return {"outcome": "created", "claim": dict(row)}
def acquire_approval_resume_lease(
    approval_id: int,
    lease_seconds: int = 300,
) -> dict:
    """Atomically acquire or recover an approval workflow resume lease."""
    if lease_seconds <= 0:
        raise ValueError("Lease duration must be positive.")

    now = time.time()
    owner = str(uuid.uuid4())
    expires_at = now + lease_seconds

    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")

        row = connection.execute(
            """
            SELECT *
            FROM approval_decision_claims
            WHERE approval_id = ?
            """,
            (approval_id,),
        ).fetchone()

        if row is None:
            return {"outcome": "missing", "claim": None}

        claim = dict(row)

        if claim["state"] != "claimed":
            return {
                "outcome": "not_claimed",
                "claim": claim,
            }

        current_expiry = claim.get("resume_lease_expires_at")

        if (
            claim.get("resume_owner") is not None
            and current_expiry is not None
            and current_expiry > now
        ):
            return {
                "outcome": "busy",
                "claim": claim,
            }

        connection.execute(
            """
            UPDATE approval_decision_claims
            SET resume_owner = ?,
                resume_lease_expires_at = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = ?
              AND state = 'claimed'
            """,
            (owner, expires_at, approval_id),
        )

        updated = connection.execute(
            """
            SELECT *
            FROM approval_decision_claims
            WHERE approval_id = ?
            """,
            (approval_id,),
        ).fetchone()

        return {
            "outcome": "acquired",
            "owner": owner,
            "claim": dict(updated),
        }


def renew_approval_resume_lease(
    approval_id: int,
    owner: str,
    lease_seconds: int = 300,
) -> bool:
    """Extend an active lease only for its current owner."""
    if lease_seconds <= 0:
        raise ValueError("Lease duration must be positive.")

    now = time.time()
    expires_at = now + lease_seconds

    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE approval_decision_claims
            SET resume_lease_expires_at = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = ?
              AND state = 'claimed'
              AND resume_owner = ?
              AND resume_lease_expires_at > ?
            """,
            (expires_at, approval_id, owner, now),
        )

        return cursor.rowcount == 1

def release_approval_resume_lease(
    approval_id: int,
    owner: str,
) -> bool:
    """Release a lease only when the caller still owns it."""
    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE approval_decision_claims
            SET resume_owner = NULL,
                resume_lease_expires_at = NULL,
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = ?
              AND resume_owner = ?
              AND state = 'claimed'
            """,
            (approval_id, owner),
        )

        return cursor.rowcount > 0

def mark_approval_workflow_resumed(
    approval_id: int,
    owner: str,
) -> dict | None:
    """Mark the workflow resumed only for the current lease owner."""
    with get_connection() as connection:
        connection.execute(
            """
            UPDATE approval_decision_claims
            SET state = 'workflow_resumed',
                resume_owner = NULL,
                resume_lease_expires_at = NULL,
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = ?
              AND state = 'claimed'
              AND resume_owner = ?
              AND resume_lease_expires_at > ?
            """,
            (approval_id, owner, time.time()),
        )

        row = connection.execute(
            """
            SELECT *
            FROM approval_decision_claims
            WHERE approval_id = ?
            """,
            (approval_id,),
        ).fetchone()

        if row is None:
            return None

        claim = dict(row)

        if claim["state"] != "workflow_resumed":
            return None

        return claim

def decide_approval_request(
    approval_id: int,
    decision: str,
    reviewer_id: str,
    decision_note: str = "",
) -> dict | None:
    """Record one decision on a pending approval request."""
    allowed_decisions = {
        "approved",
        "rejected",
        "changes_requested",
    }

    if decision not in allowed_decisions:
        raise ValueError("Unsupported approval decision.")

    reviewer = reviewer_id.strip()
    if not reviewer:
        raise ValueError("Reviewer ID cannot be empty.")

    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE approval_requests
            SET status = ?,
                reviewer_id = ?,
                decision_note = ?,
                decided_at = CURRENT_TIMESTAMP
            WHERE id = ? AND status = 'pending'
            """,
            (
                decision,
                reviewer,
                decision_note,
                approval_id,
            ),
        )

        if cursor.rowcount == 0:
            return None

        connection.execute(
            """
            INSERT INTO approval_audit_log (
                approval_id,
                event_type,
                actor_id,
                details
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                approval_id,
                decision,
                reviewer,
                decision_note,
            ),
        )

        row = connection.execute(
            "SELECT * FROM approval_requests WHERE id = ?",
            (approval_id,),
        ).fetchone()

        return dict(row)


def get_approval_audit_log(
    approval_id: int,
) -> list[dict]:
    """Return audit events for an approval request in order."""
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT * FROM approval_audit_log
            WHERE approval_id = ?
            ORDER BY id
            """,
            (approval_id,),
        ).fetchall()

        return [dict(row) for row in rows]

def list_pending_approvals() -> list[dict]:
    """Return approval requests waiting for a decision."""
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT * FROM approval_requests
            WHERE status = 'pending'
            ORDER BY created_at, id
            """
        ).fetchall()

        return [dict(row) for row in rows]



def list_pending_approvals_page(limit: int=20, offset: int=0) -> list[dict]:
    """Return approval requests waiting for a decision."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError('Limit must be an integer between 1 and 100')
    if type(offset) is not int or not 0 <= offset <= 1000000:
        raise ValueError('Offset must be an integer between 0 and 1000000')
    with get_connection() as connection:
        rows = connection.execute("\n            SELECT * FROM approval_requests\n            WHERE status = 'pending'\n            ORDER BY created_at, id\n            LIMIT ? OFFSET ?\n            ", (limit, offset)).fetchall()
        return [dict(row) for row in rows]
