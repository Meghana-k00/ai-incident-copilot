"""Multi-agent investigation pipeline using Advanced RAG."""

import logging
from src.credential_protection import credential_protection_scope
import time

from typing import Any

from langgraph.graph import END, START, StateGraph

from src.retrieval import IncidentRetriever
from src.advanced_retrieval import AdvancedRetriever

from src.investigation import (
    InvestigationState,
    prepare_incident_node,
    handle_special_request_node,
    route_after_preparation,
    retrieve_historical_memory_node,
    retrieve_knowledge_node,
    finalize_investigation_node,
    validate_investigation_output,
)

from src.agents.schemas import (
    EvidenceAgentInput,
    KnowledgeReference,
)

from src.agents.supervisor import MultiAgentSupervisor
from src.agents.report_assembler import assemble_report

from src.llm_client import OllamaClient, LLMResponseError


logger = logging.getLogger(__name__)


def generate_multi_agent_investigation_node(
    state: InvestigationState,
) -> dict[str, Any]:
    """Generate an investigation using specialized agents."""

    with credential_protection_scope(reuse_existing=True) as protector:

        start_time = time.perf_counter()

        context = state["context"]
        request_id = state.get("request_id")
        incident_id = context.get("incident_id", "unknown")

        logger.info(
            "Multi-agent generation started | "
            "request_id=%s | incident_id=%s",
            request_id or "not_available",
            incident_id,
        )

        protected_input = protector.redact_payload({
            "context": context,
            "documents": state.get("retrieved_documents", []),
        })

        safe_context = protected_input["context"]

        # Synthetic metadata must not be treated as
        # evidence about the current incident.
        incident_title = (
            None
            if context.get("metadata_is_synthetic")
            else safe_context["title"]
        )

        incident_input = EvidenceAgentInput(
            incident_title=incident_title,
            incident_description=safe_context["description"],
        )

        # Convert retrieved documents into structured
        # historical knowledge references.
        historical_knowledge = [
            KnowledgeReference(
                document_id=document["id"],
                text=document["text"],
            )
            for document in protected_input["documents"]
        ]

        client = OllamaClient(
            model=state.get("model", "qwen2.5:3b")
        )

        supervisor = MultiAgentSupervisor(
            client=client
        )

        working_memory = state.get("working_memory")

        if (
            working_memory is not None
            and not context.get("metadata_is_synthetic")
        ):
            agent_result = supervisor.run(
                incident=incident_input,
                historical_knowledge=historical_knowledge,
                request_id=request_id,
                working_memory=working_memory,
            )
        else:
            agent_result = supervisor.run(
                incident=incident_input,
                historical_knowledge=historical_knowledge,
                request_id=request_id,
            )
        # Never finalize a failed agent workflow
        # as a successful investigation.
        if agent_result.get("status") != "completed":
            logger.warning(
                "Multi-agent investigation failed | "
                "request_id=%s | incident_id=%s | "
                "failed_agent=%s",
                request_id or "not_available",
                incident_id,
                agent_result.get("failed_agent"),
            )

            raise LLMResponseError(
                "Multi-agent investigation could not "
                "produce a validated response."
            )

        report = assemble_report(
            evidence=agent_result["evidence"],
            diagnosis=agent_result["diagnosis"],
            remediation=agent_result["remediation"],
        )

        protected_result = protector.redact_payload({
            "investigation": report,
            "retrieved_documents": state.get(
                "retrieved_documents", []
            ),
        })

        report = validate_investigation_output(
            protected_result["investigation"]
        )

        duration = time.perf_counter() - start_time

        logger.info(
            "Multi-agent generation completed | "
            "request_id=%s | incident_id=%s | "
            "executed_agents=%s | skipped_agents=%s | "
            "agent_durations=%s | duration_seconds=%.3f",
            request_id or "not_available",
            incident_id,
            agent_result["executed_agents"],
            agent_result["skipped_agents"],
            agent_result["agent_durations"],
            duration,
        )

        output = {"investigation": report}

        if protected_result["retrieved_documents"] != state.get(
            "retrieved_documents", []
        ):
            output["retrieved_documents"] = (
                protected_result["retrieved_documents"]
            )

        return output



def build_multi_agent_investigation_graph():
    """Build and compile the multi-agent investigation workflow."""

    workflow = StateGraph(InvestigationState)

    workflow.add_node(
        "prepare_incident",
        prepare_incident_node,
    )

    workflow.add_node(
        "handle_special_request",
        handle_special_request_node,
    )

    workflow.add_node(
        "retrieve_historical_memory",
        retrieve_historical_memory_node,
    )

    workflow.add_node(
        "retrieve_knowledge",
        retrieve_knowledge_node,
    )

    workflow.add_node(
        "generate_multi_agent_investigation",
        generate_multi_agent_investigation_node,
    )

    workflow.add_node(
        "finalize_investigation",
        finalize_investigation_node,
    )

    workflow.add_edge(
        START,
        "prepare_incident",
    )

    workflow.add_conditional_edges(
        "prepare_incident",
        route_after_preparation,
        {
            "special_request": "handle_special_request",
            "retrieve_knowledge": "retrieve_historical_memory",
        },
    )

    workflow.add_edge(
        "handle_special_request",
        "finalize_investigation",
    )

    workflow.add_edge(
        "retrieve_historical_memory",
        "retrieve_knowledge",
    )

    workflow.add_edge(
        "retrieve_knowledge",
        "generate_multi_agent_investigation",
    )

    workflow.add_edge(
        "generate_multi_agent_investigation",
        "finalize_investigation",
    )

    workflow.add_edge(
        "finalize_investigation",
        END,
    )

    return workflow.compile()


multi_agent_investigation_graph = (
    build_multi_agent_investigation_graph()
)


def investigate_incident_multi_agent(
    incident: dict[str, Any],
    model: str = "qwen2.5:3b",
    retriever: IncidentRetriever | AdvancedRetriever | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Run the multi-agent investigation pipeline."""

    start_time = time.perf_counter()
    incident_id = incident.get("id", "unknown")

    logger.info(
        "Multi-agent investigation started | "
        "request_id=%s | incident_id=%s | model=%s",
        request_id or "not_available",
        incident_id,
        model,
    )

    state: InvestigationState = {
        "incident": incident,
        "model": model,
        "retriever": retriever,
        "request_id": request_id,
    }

    try:
        result = multi_agent_investigation_graph.invoke(
            state
        )

    except Exception:
        duration = time.perf_counter() - start_time

        logger.error(
            "Multi-agent investigation failed | "
            "request_id=%s | incident_id=%s | "
            "model=%s | duration_seconds=%.3f",
            request_id or "not_available",
            incident_id,
            model,
            duration,
        )

        raise

    duration = time.perf_counter() - start_time

    logger.info(
        "Multi-agent investigation completed | "
        "request_id=%s | incident_id=%s | "
        "model=%s | retrieved_documents=%d | "
        "total_duration_seconds=%.3f",
        request_id or "not_available",
        incident_id,
        model,
        len(result.get("retrieved_documents", [])),
        duration,
    )

    return result["result"]