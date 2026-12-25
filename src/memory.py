import json
import re

from datetime import datetime, timedelta, timezone
from typing import TypedDict
from uuid import uuid4

from src.database import (
    get_connection,
    get_read_only_connection,
)
from src.memory_schemas import (
    MAX_INCIDENT_ID,
    EpisodicMemory,
    VerifiedMemoryInput,
)

MAX_WORKING_MEMORIES = 3
DEFAULT_MEMORY_RETENTION_DAYS = 30


class WorkingMemory(TypedDict):
    """Temporary memory belonging to one investigation."""

    investigation_id: str
    historical_memories: tuple[EpisodicMemory, ...]


def initialize_working_memory() -> WorkingMemory:
    """Create independent memory for a new investigation."""

    return {
        "investigation_id": str(uuid4()),
        "historical_memories": (),
    }


def store_verified_memory(
    memory: VerifiedMemoryInput,
) -> EpisodicMemory:
    """Store a validated historical incident experience."""

    if type(memory) is not VerifiedMemoryInput:
        raise TypeError(
            "Memory must be a VerifiedMemoryInput object"
        )

    # Revalidate input before crossing the storage boundary.
    memory = VerifiedMemoryInput.model_validate(
        memory.model_dump()
    )

    with get_connection() as connection:

        # Serialize competing memory writes.
        connection.execute("BEGIN IMMEDIATE")

        incident = connection.execute(
            """
            SELECT id, service_name
            FROM incidents
            WHERE id = ?
            """,
            (memory.incident_id,),
        ).fetchone()

        if incident is None:
            raise ValueError(
                "Memory source incident does not exist"
            )

        if incident["service_name"].strip() != memory.service_name:
            raise ValueError(
                "Memory service does not match source incident"
            )

        existing_memory = connection.execute(
            """
            SELECT memory_id
            FROM incident_memories
            WHERE incident_id = ?
                AND status = 'active'
            """,
            (memory.incident_id,),
        ).fetchone()

        if existing_memory is not None:
            raise ValueError(
                "An active memory already exists for this incident"
            )

        created_at = datetime.now(timezone.utc)

        expires_at = created_at + timedelta(
            days=DEFAULT_MEMORY_RETENTION_DAYS
        )

        cursor = connection.execute(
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
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory.incident_id,
                memory.service_name,
                memory.symptom_summary,
                memory.verified_root_cause,
                memory.verified_resolution,
                memory.verification_evidence,
                memory.verified_by,
                memory.verified_at.isoformat(
                    timespec="microseconds"
                ),
                created_at.isoformat(
                    timespec="microseconds"
                ),
                expires_at.isoformat(
                    timespec="microseconds"
                ),
                "active",
            ),
        )

        return EpisodicMemory(
            **memory.model_dump(),
            memory_id=cursor.lastrowid,
            created_at=created_at,
            expires_at=expires_at,
            status="active",
        )

def _deserialize_memory(row) -> EpisodicMemory:
    """Convert a stored SQLite record into a validated memory."""

    data = dict(row)

    for field in (
        "verified_at",
        "created_at",
        "expires_at",
    ):
        data[field] = datetime.fromisoformat(data[field])

    return EpisodicMemory.model_validate(data)


def get_memory_by_id(
    memory_id: int,
) -> EpisodicMemory | None:
    """Retrieve a historical memory record by its unique ID."""

    if (
        type(memory_id) is not int
        or memory_id < 1
        or memory_id > MAX_INCIDENT_ID
    ):
        raise ValueError(
            "Memory ID must be a valid positive integer"
        )

    with get_read_only_connection() as connection:
        row = connection.execute(
            """
            SELECT
                memory_id,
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
            (memory_id,),
        ).fetchone()

        if row is None:
            return None

        return _deserialize_memory(row)


MAX_MEMORY_CANDIDATES = 50


def get_eligible_memories(
    service_name: str,
    current_incident_id: int,
    limit: int = MAX_MEMORY_CANDIDATES,
) -> tuple[EpisodicMemory, ...]:
    """Retrieve bounded historical memory candidates."""

    if (
        type(service_name) is not str
        or not service_name.strip()
        or len(service_name.strip()) > 200
    ):
        raise ValueError(
            "Service name must be a valid non-empty string"
        )

    if (
        type(current_incident_id) is not int
        or current_incident_id < 1
        or current_incident_id > MAX_INCIDENT_ID
    ):
        raise ValueError(
            "Current incident ID must be a valid positive integer"
        )

    if (
        type(limit) is not int
        or limit < 1
        or limit > MAX_MEMORY_CANDIDATES
    ):
        raise ValueError(
            "Memory candidate limit must be between 1 and 50"
        )

    service_name = service_name.strip()

    current_time = datetime.now(timezone.utc).isoformat(
        timespec="microseconds"
    )

    with get_read_only_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                memory_id,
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
            WHERE service_name = ?
                AND status = 'active'
                AND expires_at > ?
                AND incident_id != ?
            ORDER BY verified_at DESC, memory_id DESC
            LIMIT ?
            """,
            (
                service_name,
                current_time,
                current_incident_id,
                limit,
            ),
        ).fetchall()

        return tuple(
            _deserialize_memory(row)
            for row in rows
        )


MIN_MEMORY_RELEVANCE = 0.30

MEMORY_STOP_WORDS = frozenset({
    "a", "an", "the",
    "is", "are", "was", "were",
    "in", "on", "at", "to", "of", "for",
    "and", "or", "with", "from", "by", "as",
    "it", "this", "that",
    "has", "have", "had",
    "be", "been", "being",
})



def _tokenize_memory_text(text: str) -> frozenset[str]:
    """Extract normalized meaningful tokens from incident text."""

    if type(text) is not str:
        raise TypeError(
            "Memory relevance text must be a string"
        )

    normalized_text = normalize_memory_text(text)

    tokens = re.findall(
        r"[a-z0-9]+",
        normalized_text,
    )

    return frozenset(
        token
        for token in tokens
        if token not in MEMORY_STOP_WORDS
    )



def calculate_memory_relevance(
    current_symptoms: str,
    historical_symptoms: str,
) -> float:
    """Calculate deterministic Jaccard symptom similarity."""

    current_tokens = _tokenize_memory_text(
        current_symptoms
    )

    historical_tokens = _tokenize_memory_text(
        historical_symptoms
    )

    if not current_tokens or not historical_tokens:
        return 0.0

    shared_tokens = (
        current_tokens & historical_tokens
    )

    all_tokens = (
        current_tokens | historical_tokens
    )

    return len(shared_tokens) / len(all_tokens)


MAX_MEMORY_QUERY_LENGTH = 10000



def retrieve_relevant_memories(
    current_symptoms: str,
    service_name: str,
    current_incident_id: int,
    top_k: int = MAX_WORKING_MEMORIES,
) -> tuple[EpisodicMemory, ...]:
    """Retrieve ranked compatible historical memories."""

    if (
        type(current_symptoms) is not str
        or not current_symptoms.strip()
        or len(current_symptoms) > MAX_MEMORY_QUERY_LENGTH
    ):
        raise ValueError(
            "Current symptoms must be a valid non-empty string"
        )

    if (
        type(top_k) is not int
        or top_k < 1
        or top_k > MAX_WORKING_MEMORIES
    ):
        raise ValueError(
            "Memory top_k must be between 1 and 3"
        )

    candidates = get_eligible_memories(
        service_name=service_name,
        current_incident_id=current_incident_id,
        limit=MAX_MEMORY_CANDIDATES,
    )

    # Load the matching extension after the existing memory
    # module has initialized its public similarity helpers.
    from src.memory_relevance import (
        assess_memory_relevance,
    )

    legacy_ranked: list[
        tuple[float, EpisodicMemory]
    ] = []

    concept_ranked: list[
        tuple[int, float, EpisodicMemory]
    ] = []

    for memory in candidates:

        decision = assess_memory_relevance(
            current_symptoms,
            memory.symptom_summary,
            service_name,
            additional_historical_texts=(
                memory.verified_root_cause,
                memory.verified_resolution,
            ),
        )

        if not decision["accepted"]:
            continue

        score = decision["original_similarity"]

        if score >= MIN_MEMORY_RELEVANCE:

            legacy_ranked.append(
                (score, memory)
            )

        else:

            concept_ranked.append(
                (
                    len(decision["shared_concepts"]),
                    score,
                    memory,
                )
            )

    # Preserve the existing score, verification time and
    # memory identifier ordering for legacy matches.
    legacy_ranked.sort(
        key=lambda item: (
            item[0],
            item[1].verified_at,
            item[1].memory_id,
        ),
        reverse=True,
    )

    # Concept matches may fill unused retrieval capacity.
    # They cannot displace higher-priority legacy matches.
    concept_ranked.sort(
        key=lambda item: (
            item[0],
            item[1],
            item[2].verified_at,
            item[2].memory_id,
        ),
        reverse=True,
    )

    ranked_memories = (
        tuple(
            memory
            for _, memory in legacy_ranked
        )
        + tuple(
            memory
            for _, _, memory in concept_ranked
        )
    )

    return ranked_memories[:top_k]
HTTP_STATUS_PATTERN = re.compile(
    r"\b(?:http(?:\s+status)?|status(?:\s+code)?)"
    r"[\s:=\-]+([1-5][0-9]{2})\b",
    re.IGNORECASE,
)

INFRASTRUCTURE_RESOURCE_PATTERNS = {
    "cpu": re.compile(
        r"\b(?:cpu|processor)\b",
        re.IGNORECASE,
    ),
    "memory": re.compile(
        r"\b(?:memory|ram)\b",
        re.IGNORECASE,
    ),
    "disk": re.compile(
        r"\b(?:disk|filesystem)\b",
        re.IGNORECASE,
    ),
}

def _extract_http_status_codes(
    text: str,
) -> frozenset[str]:
    """Extract explicitly identified HTTP status codes."""

    return frozenset(
        HTTP_STATUS_PATTERN.findall(text)
    )


def _extract_infrastructure_resources(
    text: str,
) -> frozenset[str]:
    """Identify explicitly mentioned infrastructure resources."""

    return frozenset(
        resource
        for resource, pattern
        in INFRASTRUCTURE_RESOURCE_PATTERNS.items()
        if pattern.search(text)
    )



def are_memories_compatible(
    current_symptoms: str,
    historical_symptoms: str,
    service_name: str,
) -> bool:
    """Reject selected conflicting technical indicators."""

    if (
        type(current_symptoms) is not str
        or type(historical_symptoms) is not str
        or type(service_name) is not str
    ):
        raise TypeError(
            "Memory compatibility inputs must be strings"
        )

    current_codes = _extract_http_status_codes(
        current_symptoms
    )

    historical_codes = _extract_http_status_codes(
        historical_symptoms
    )

    if (
        current_codes
        and historical_codes
        and current_codes.isdisjoint(historical_codes)
    ):
        return False

    if service_name.strip().lower() == "infrastructure":

        current_resources = (
            _extract_infrastructure_resources(
                current_symptoms
            )
        )

        historical_resources = (
            _extract_infrastructure_resources(
                historical_symptoms
            )
        )

        if (
            current_resources
            and historical_resources
            and current_resources.isdisjoint(
                historical_resources
            )
        ):
            return False

        if has_resource_condition_conflict(
            current_symptoms,
            historical_symptoms,
        ):
            return False

    return True

MEMORY_SYNONYM_RULES = (
    (
        re.compile(
            r"\bhostname[\s-]+lookup\b",
            re.IGNORECASE,
        ),
        "dns resolution",
    ),
    (
        re.compile(
            r"\bdns[\s-]+lookup\b",
            re.IGNORECASE,
        ),
        "dns resolution",
    ),
    (
        re.compile(
            r"\bname[\s-]+resolution\b",
            re.IGNORECASE,
        ),
        "dns resolution",
    ),
    (
        re.compile(
            r"\b(?:unsuccessful|failed)\b",
            re.IGNORECASE,
        ),
        "failure",
    ),
    (
        re.compile(
            r"\btimeouts\b",
            re.IGNORECASE,
        ),
        "timeout",
    ),
    (
        re.compile(
            r"\bprocessor\b",
            re.IGNORECASE,
        ),
        "cpu",
    ),
    (
        re.compile(
            r"\bram\b",
            re.IGNORECASE,
        ),
        "memory",
    ),
    (
        re.compile(
            r"\butilisation\b",
            re.IGNORECASE,
        ),
        "utilization",
    ),
)


def normalize_memory_text(text: str) -> str:
    """Normalize selected technical terms for memory retrieval."""

    if type(text) is not str:
        raise TypeError(
            "Memory normalization text must be a string"
        )

    normalized = text.lower()

    for pattern, replacement in MEMORY_SYNONYM_RULES:
        normalized = pattern.sub(
            replacement,
            normalized,
        )

    return normalized

# =========================================================
# Resource-specific negation compatibility
# =========================================================

RESOURCE_CONDITION_PATTERN = re.compile(
    r"\b(?P<resources>"
    r"(?:cpu|memory|disk|filesystem)"
    r"(?:"
    r"(?:\s*,\s*(?:and\s+)?|\s+and\s+)"
    r"(?:cpu|memory|disk|filesystem)"
    r")*"
    r")\b"
    r"(?:\s+(?:utilization|usage|load))?"
    r"(?:\s+(?:is|was|are|were|remains|remain))?"
    r"\s+(?P<negation>not\s+)?"
    r"(?P<condition>critical|high|elevated|normal)\b",
    re.IGNORECASE,
)

def _extract_resource_conditions(
    text: str,
) -> dict[str, frozenset[str]]:
    """Extract individual and coordinated resource conditions."""

    normalized = normalize_memory_text(text)

    conditions: dict[str, set[str]] = {}

    for match in RESOURCE_CONDITION_PATTERN.finditer(
        normalized
    ):
        resources = re.findall(
            r"\b(?:cpu|memory|disk|filesystem)\b",
            match.group("resources"),
        )

        condition = match.group("condition")

        if match.group("negation") is not None:
            condition = f"not_{condition}"

        for resource in resources:

            if resource == "filesystem":
                resource = "disk"

            conditions.setdefault(
                resource,
                set(),
            ).add(condition)

    return {
        resource: frozenset(values)
        for resource, values in conditions.items()
    }

def has_resource_condition_conflict(
    current_symptoms: str,
    historical_symptoms: str,
) -> bool:
    """Detect selected contradictory resource conditions."""

    if (
        type(current_symptoms) is not str
        or type(historical_symptoms) is not str
    ):
        raise TypeError(
            "Resource condition inputs must be strings"
        )

    current = _extract_resource_conditions(
        current_symptoms
    )

    historical = _extract_resource_conditions(
        historical_symptoms
    )

    abnormal_conditions = {
        "critical",
        "high",
        "elevated",
    }

    shared_resources = (
        current.keys() & historical.keys()
    )

    for resource in shared_resources:

        current_conditions = current[resource]
        historical_conditions = historical[resource]

        # Ambiguous or changing conditions are not
        # automatically treated as contradictions.
        if (
            len(current_conditions) != 1
            or len(historical_conditions) != 1
        ):
            continue

        current_condition = next(
            iter(current_conditions)
        )

        historical_condition = next(
            iter(historical_conditions)
        )

        # Explicit positive versus negative condition.
        if (
            current_condition
            == f"not_{historical_condition}"
            or historical_condition
            == f"not_{current_condition}"
        ):
            return True

        # Explicitly normal versus abnormal condition.
        if (
            current_condition == "normal"
            and historical_condition
            in abnormal_conditions
        ):
            return True

        if (
            historical_condition == "normal"
            and current_condition
            in abnormal_conditions
        ):
            return True

    return False

# =========================================================
# Bounded working memory attachment
# =========================================================

def attach_historical_memories(
    working_memory: WorkingMemory,
    historical_memories: tuple[EpisodicMemory, ...],
) -> WorkingMemory:
    """Return a new working memory with validated history."""

    if type(working_memory) is not dict:
        raise TypeError(
            "Working memory must be a dictionary"
        )

    if set(working_memory) != {
        "investigation_id",
        "historical_memories",
    }:
        raise ValueError(
            "Invalid working memory structure"
        )

    investigation_id = working_memory[
        "investigation_id"
    ]

    if (
        type(investigation_id) is not str
        or not investigation_id.strip()
    ):
        raise ValueError(
            "Invalid investigation ID"
        )

    if type(historical_memories) is not tuple:
        raise TypeError(
            "Historical memories must be a tuple"
        )

    if len(historical_memories) > MAX_WORKING_MEMORIES:
        raise ValueError(
            "Working memory capacity exceeded"
        )

    seen_memory_ids: set[int] = set()
    seen_incident_ids: set[int] = set()

    now = datetime.now(timezone.utc)

    for memory in historical_memories:

        if type(memory) is not EpisodicMemory:
            raise TypeError(
                "Historical memory must be EpisodicMemory"
            )

        # Revalidate the record at the attachment boundary.
        EpisodicMemory.model_validate(
            memory.model_dump()
        )

        if memory.status != "active":
            raise ValueError(
                "Only active memories can be attached"
            )

        if memory.expires_at <= now:
            raise ValueError(
                "Expired memories cannot be attached"
            )

        if memory.memory_id in seen_memory_ids:
            raise ValueError(
                "Duplicate historical memory ID"
            )

        if memory.incident_id in seen_incident_ids:
            raise ValueError(
                "Duplicate historical incident ID"
            )

        seen_memory_ids.add(memory.memory_id)
        seen_incident_ids.add(memory.incident_id)

    return {
        "investigation_id": investigation_id,
        "historical_memories": historical_memories,
    }

# =========================================================
# Historical memory context formatting
# =========================================================

MAX_MEMORY_CONTEXT_SYMPTOMS = 300
MAX_MEMORY_CONTEXT_CAUSE = 300
MAX_MEMORY_CONTEXT_RESOLUTION = 400
MAX_HISTORICAL_CONTEXT_LENGTH = 6000


def _truncate_memory_context_text(
    text: str,
    max_length: int,
) -> str:
    """Bound historical text without modifying stored memory."""

    if len(text) <= max_length:
        return text

    return text[:max_length - 3] + "..."


def format_historical_memory_context(
    working_memory: WorkingMemory,
) -> str:
    """Serialize bounded historical data for model consumption."""

    # Revalidate the attachment before formatting.
    validated_memory = attach_historical_memories(
        working_memory,
        working_memory["historical_memories"],
    )

    historical_memories = validated_memory[
        "historical_memories"
    ]

    records: list[dict[str, str]] = []

    for index, memory in enumerate(
        historical_memories,
        start=1,
    ):

        record = {
            "historical_reference": f"M{index}",
            "service_name": memory.service_name,
            "historical_symptoms": (
                _truncate_memory_context_text(
                    memory.symptom_summary,
                    MAX_MEMORY_CONTEXT_SYMPTOMS,
                )
            ),
            "historical_root_cause": (
                _truncate_memory_context_text(
                    memory.verified_root_cause,
                    MAX_MEMORY_CONTEXT_CAUSE,
                )
            ),
            "historical_resolution": (
                _truncate_memory_context_text(
                    memory.verified_resolution,
                    MAX_MEMORY_CONTEXT_RESOLUTION,
                )
            ),
        }

        records.append(record)

    def serialize() -> str:

        return json.dumps(
            {
                "context_type": "historical_memory",
                "evidence_status": (
                    "historical_only_not_current_evidence"
                ),
                "memories": records,
            },
            ensure_ascii=True,
            separators=(",", ":"),
        )

    serialized_context = serialize()

    # Preserve complete JSON records and remove the
    # lowest-ranked memories if the budget is exceeded.
    while (
        len(serialized_context)
        > MAX_HISTORICAL_CONTEXT_LENGTH
        and records
    ):

        records.pop()

        serialized_context = serialize()

    return serialized_context
