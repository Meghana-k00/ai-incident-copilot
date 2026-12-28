import logging
from src.credential_protection import (
    credential_protection_scope,
    protect_external_payload,
)
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request

from src.models import IncidentCreate, IncidentResponse, IncidentUpdate
from src import database
from src.investigation import investigate_incident
from src.multi_agent_investigation import investigate_incident_multi_agent
from src.advanced_retrieval import AdvancedRetriever
from fastapi import Depends, HTTPException
from src.auth import require_reviewer
from src.models import ApprovalDecision
import os
from langgraph.checkpoint.sqlite import SqliteSaver
from src.approval_workflow import build_approval_graph
import uuid
from src.models import ApprovalRequestCreate

from src.approval_workflow import resume_approval
from src.approval_workflow import get_completed_approval_decision
import json
from contextvars import ContextVar

from src.concurrency import (
    InferenceCapacityError,
    InferenceQueueTimeoutError,
)
from src.request_limits import RequestBodyLimitMiddleware
from fastapi import Query
request_id_context: ContextVar[str | None] = ContextVar(
    "request_id",
    default=None,
)
class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None),
        }

        return json.dumps(log_data)

class RequestIdFilter(logging.Filter):
    def filter(self, record):
        if not hasattr(record, "request_id"):
            record.request_id = request_id_context.get()

        return True
handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
handler.addFilter(RequestIdFilter())

logging.basicConfig(
    level=logging.INFO,
    handlers=[handler],
    force=True,
)

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.startup_complete = False
    app.state.checkpoint_db_path = None
    logger.info("Starting AI Incident Copilot")

    database.init_db()
    logger.info("Database initialized")

    app.state.retriever = AdvancedRetriever()
    logger.info("Advanced incident retriever initialized")

    checkpoint_db = os.getenv(
        "APPROVAL_CHECKPOINT_DB",
        str(database.DATA_DIR / "approval_checkpoints.sqlite"),
    )

    with SqliteSaver.from_conn_string(checkpoint_db) as checkpointer:
        checkpointer.setup()
        app.state.approval_graph = build_approval_graph(checkpointer)

        logger.info("Approval workflow initialized")

        app.state.checkpoint_db_path = checkpoint_db
        app.state.startup_complete = True
        try:
            yield
        finally:
            app.state.startup_complete = False
            app.state.checkpoint_db_path = None

    logger.info("Shutting down AI Incident Copilot")



app = FastAPI(
    title="AI Incident Copilot",
    description="An AI-powered assistant for incident investigation.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(RequestBodyLimitMiddleware)


@app.middleware("http")
async def log_requests(request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id

    token = request_id_context.set(request_id)
    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        duration = time.perf_counter() - start_time

        response.headers["X-Request-ID"] = request_id

        logger.info(
            "Request completed | request_id=%s | method=%s | path=%s | status_code=%s | duration_seconds=%.3f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration,
        )
        return response

    except Exception:
        duration = time.perf_counter() - start_time

        logger.exception(
            "Request failed | method=%s | path=%s | duration_seconds=%.3f",
            request.method,
            request.url.path,
            duration,
        )
        raise

    finally:
        request_id_context.reset(token)

@app.get("/")
def home():
    return {
        "message": "AI Incident Copilot API is running!",
        "status": "healthy",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "ai-incident-copilot",
    }


@app.get("/health/live")
def liveness_check():
    """Report application responsiveness without dependency checks."""
    return {
        "status": "alive",
        "service": "ai-incident-copilot",
    }


@app.get(
    "/health/ready",
    responses={
        503: {
            "description": "Application not ready"
        }
    },
)
def readiness_check():
    """Report local application and storage readiness."""
    from fastapi.responses import JSONResponse

    ready = False

    try:
        ready = (
            getattr(
                app.state,
                "startup_complete",
                False,
            ) is True
            and _check_incident_database() is True
            and _check_checkpoint_database(app) is True
            and _check_retrieval_storage(app) is True
        )

    except Exception:
        ready = False

    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "not_ready",
            "service": "ai-incident-copilot",
        },
        headers={"Cache-Control": "no-store"},
    )


def _check_sqlite_tables(
    database_path,
    required_tables: frozenset[str],
) -> bool:
    """Check existing SQLite tables without logical writes."""
    import sqlite3
    from contextlib import closing
    from pathlib import Path

    try:
        path = Path(database_path).resolve()

        if not path.is_file():
            return False

        database_uri = path.as_uri() + "?mode=ro"

        with closing(
            sqlite3.connect(
                database_uri,
                uri=True,
                timeout=0.25,
            )
        ) as connection:

            connection.execute(
                "PRAGMA query_only = ON"
            )

            available_tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table'"
                )
            }

            return required_tables.issubset(
                available_tables
            )

    except (
        sqlite3.Error,
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
    ):
        return False


def _check_incident_database() -> bool:
    """Check availability of the required incident schema."""
    return _check_sqlite_tables(
        database.DATABASE_PATH,
        frozenset({
            "incidents",
            "approval_requests",
            "approval_audit_log",
            "approval_decision_claims",
            "incident_memories",
        }),
    )


@app.post("/incidents", response_model=IncidentResponse, status_code=201)
def create_incident(incident: IncidentCreate):
    return database.create_incident(
        title=incident.title,
        description=incident.description,
        severity=incident.severity,
        service_name=incident.service_name,
    )


@app.get("/incidents", response_model=list[IncidentResponse])
def list_incidents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=1_000_000),
):
    return database.get_incidents_page(
        limit=limit,
        offset=offset,
    )


@app.get("/incidents/{incident_id}", response_model=IncidentResponse)
def get_incident(incident_id: int):
    incident = database.get_incident_by_id(incident_id)

    if incident is None:
        raise HTTPException(
            status_code=404,
            detail="Incident not found",
        )

    return incident


@app.patch("/incidents/{incident_id}/status", response_model=IncidentResponse)
def update_incident(
    incident_id: int,
    update: IncidentUpdate,
):
    updated_incident = database.update_incident_status(
        incident_id,
        update.status,
    )

    if updated_incident is None:
        raise HTTPException(
            status_code=404,
            detail="Incident not found",
        )

    return updated_incident


@app.delete("/incidents/{incident_id}")
def delete_incident_endpoint(incident_id: int):
    deleted = database.delete_incident(incident_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Incident not found",
        )

    return {
        "message": "Incident deleted successfully",
        "id": incident_id,
    }



@app.post("/incidents/{incident_id}/investigate")
def investigate_incident_endpoint(
    incident_id: int,
    request: Request,
    architecture: Literal["single_agent", "multi_agent"] = "single_agent",
):

    with credential_protection_scope() as protector:
        incident = database.get_incident_by_id(incident_id)

        if incident is None:
            raise HTTPException(
                status_code=404,
                detail="Incident not found",
            )

        # Preserve existing investigator error handling for
        # non-dictionary test doubles and unexpected record types.
        if isinstance(incident, dict):

            protector.redact_payload({
                key: value
                for key, value in incident.items()
                if isinstance(value, str)
            })

        investigator = (
            investigate_incident_multi_agent
            if architecture == "multi_agent"
            else investigate_incident
        )

        logger.info(
            "Investigation architecture selected | incident_id=%s | architecture=%s",
            incident_id,
            architecture,
        )

        try:
            result = investigator(
                incident,
                retriever=getattr(app.state, "retriever", None),
                request_id=request.state.request_id,
            )
            result = protect_external_payload(
                result,
                protector,
            )

        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=protector.redact_text(str(exc)),
            ) from None
        except InferenceQueueTimeoutError:
            logger.warning(
                "Investigation queue wait expired | incident_id=%s",
                incident_id,
            )

            raise HTTPException(
                status_code=503,
                detail=(
                    "Inference queue wait expired. "
                    "Please retry later."
                ),
                headers={"Retry-After": "10"},
            ) from None

        except InferenceCapacityError:
            logger.warning(
                "Investigation capacity exhausted | incident_id=%s",
                incident_id,
            )

            raise HTTPException(
                status_code=503,
                detail=(
                    "Inference capacity exhausted. "
                    "Please retry later."
                ),
                headers={"Retry-After": "10"},
            ) from None

        except RuntimeError as exc:
            raise HTTPException(
                status_code=503,
                detail=protector.redact_text(str(exc)),
            ) from None

        return result

@app.get("/approvals/pending")
def read_pending_approvals(
    reviewer: dict = Depends(require_reviewer),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=1_000_000),
):
    return database.list_pending_approvals_page(
        limit=limit,
        offset=offset,
    )



@app.get("/approvals/{approval_id}")
def read_approval(
    approval_id: int,
    reviewer: dict = Depends(require_reviewer),
):
    approval = database.get_approval_request(approval_id)

    if approval is None:
        raise HTTPException(
            status_code=404,
            detail="Approval request not found.",
        )

    return approval




@app.post("/approvals/{approval_id}/decision")
def submit_approval_decision(
    approval_id: int,
    decision: ApprovalDecision,
    reviewer: dict = Depends(require_reviewer),
):
    approval = database.get_approval_request(approval_id)

    if approval is None:
        raise HTTPException(
            status_code=404,
            detail="Approval request not found.",
        )

    if approval["status"] != "pending":
        raise HTTPException(
            status_code=409,
            detail="This approval request has already been decided.",
        )

    thread_id = approval.get("workflow_thread_id")
    if not thread_id:
        raise HTTPException(
            status_code=409,
            detail="This approval request is not linked to a workflow.",
        )

    # Claim the decision atomically before resuming the workflow.
    try:
        claim_result = database.claim_approval_decision(
            approval_id=approval_id,
            decision=decision.decision,
            reviewer_id=reviewer["reviewer_id"],
            decision_note=decision.decision_note,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Could not claim the approval decision.",
        ) from exc

    outcome = claim_result["outcome"]
    claim = claim_result["claim"]

    if outcome == "missing":
        raise HTTPException(
            status_code=404,
            detail="Approval request not found.",
        )

    if outcome == "conflict":
        raise HTTPException(
            status_code=409,
            detail=(
                "A different decision has already been claimed "
                "for this approval, or the approval is no longer pending."
            ),
        )

    if outcome not in {"created", "existing"} or claim is None:
        raise HTTPException(
            status_code=500,
            detail="Unexpected approval decision claim result.",
        )

    workflow_result = None

    if claim["state"] == "claimed":
        try:
            lease_result = database.acquire_approval_resume_lease(
                approval_id=approval_id,
                lease_seconds=300,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="Could not acquire the workflow resume lease.",
            ) from exc

        if lease_result["outcome"] == "busy":
            raise HTTPException(
                status_code=409,
                detail=(
                    "Another request is processing this approval. "
                    "Retry the same decision shortly."
                ),
            )

        if lease_result["outcome"] != "acquired":
            raise HTTPException(
                status_code=409,
                detail="The approval workflow is not available for resumption.",
            )

        lease_owner = lease_result["owner"]

        try:
            try:
                completed_decision = get_completed_approval_decision(
                    app.state.approval_graph,
                    thread_id,
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Could not inspect the approval workflow checkpoint.",
                ) from exc

            if completed_decision is not None:
                if completed_decision != claim["decision"]:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            "The workflow checkpoint contains a different "
                            "decision. Manual reconciliation is required."
                        ),
                    )

                workflow_result = {"decision": completed_decision}

            else:
                try:
                    workflow_result = resume_approval(
                        app.state.approval_graph,
                        thread_id,
                        claim["decision"],
                    )
                except Exception as exc:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "Could not resume the approval workflow. "
                            "Retry using the same decision and review details."
                        ),
                    ) from exc

            try:
                claim = database.mark_approval_workflow_resumed(
                    approval_id,
                    lease_owner,
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "The workflow resumed, but its completion state "
                        "could not be saved. Retry the same decision."
                    ),
                ) from exc

            if claim is None:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Workflow completion could not be confirmed. "
                        "Retry the same decision."
                    ),
                )

        finally:
            # Releases only this owner's lease while the claim is still
            # in the 'claimed' state. After a successful mark, it is a no-op.
            try:
                database.release_approval_resume_lease(
                    approval_id,
                    lease_owner,
                )
            except Exception:
                # An unreleased lease will expire and can be recovered.
                pass

    elif claim["state"] != "workflow_resumed":
        raise HTTPException(
            status_code=409,
            detail="The approval claim is in an unexpected state.",
        )
    # Finalize using the saved decision. A retry after state persistence
    # skips workflow resumption and retries this database operation.
    updated_approval = database.decide_approval_request(
        approval_id=approval_id,
        decision=claim["decision"],
        reviewer_id=claim["reviewer_id"],
        decision_note=claim["decision_note"],
    )

    if updated_approval is None:
        raise HTTPException(
            status_code=409,
            detail=(
                "The workflow resumed, but the approval record could "
                "not be finalized. The saved decision claim is preserved."
            ),
        )

    return {
        "approval": updated_approval,
        "workflow": workflow_result,
        "message": "Decision recorded and workflow resumed.",
    }

@app.post("/incidents/{incident_id}/approval-request")
def create_incident_approval_request(
    incident_id: int,
    request: ApprovalRequestCreate,
):
    incident = database.get_incident_by_id(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found.")

    thread_id = str(uuid.uuid4())

    approval = database.create_approval_request(
        incident_id=incident_id,
        proposed_action=request.proposed_action,
        workflow_thread_id=thread_id,
    )

    if approval is None:
        raise HTTPException(
            status_code=400,
            detail="Could not create approval request.",
        )

    try:
        app.state.approval_graph.invoke(
            {
                "approval_id": approval["id"],
                "proposed_action": approval["proposed_action"],
                "decision": "",
            },
            config={"configurable": {"thread_id": thread_id}},
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Could not start the approval workflow.",
        ) from exc

    return {
        "approval": approval,
        "status": "pending",
        "message": "Approval request created and is waiting for human review.",
    }

def _check_checkpoint_database(application) -> bool:
    """Check initialized approval checkpoint availability."""
    state = application.state

    if getattr(state, "startup_complete", False) is not True:
        return False

    if getattr(state, "approval_graph", None) is None:
        return False

    path = getattr(state, "checkpoint_db_path", None)

    if path is None:
        return False

    return _check_sqlite_tables(
        path,
        frozenset(['checkpoints', 'writes']),
    )


def _check_retrieval_storage(application) -> bool:
    """Check accessibility of the initialized retrieval collection."""
    state = application.state

    if getattr(state, "startup_complete", False) is not True:
        return False

    try:
        advanced = getattr(state, "retriever", None)

        if advanced is None:
            return False

        retriever = getattr(advanced, "retriever", None)

        if retriever is None:
            return False

        collection = getattr(retriever, "collection", None)

        if collection is None:
            return False

        count = collection.count()

        return type(count) is int and count >= 0

    except Exception:
        return False
