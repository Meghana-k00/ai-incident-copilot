"""Deterministic supervisor for multi-agent investigations."""

import logging
import time
import json

from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from src.agents.evidence_agent import EvidenceAgent
from src.agents.diagnosis_agent import DiagnosisAgent
from src.agents.remediation_agent import RemediationAgent
from src.agents.conflict_detection import (
    has_potential_status_conflict,
)
from src.agents.schemas import (
    EvidenceAgentInput,
    EvidenceAgentOutput,
    DiagnosisAgentInput,
    DiagnosisAgentOutput,
    DiagnosticCheck,
    RemediationAgentInput,
    RemediationAgentOutput,
    KnowledgeReference,
    DiagnosisMemoryReference,
    RemediationMemoryReference,
)

from src.agents.validation import (
    validate_evidence_grounding,
    validate_diagnosis_references,
    validate_remediation_references,
)

from src.llm_client import (
    OllamaClient,
    LLMClientError,
)
from src.memory import (
    WorkingMemory,
    format_historical_memory_context,
)

from src.execution_budget import remaining_budget

logger = logging.getLogger(__name__)


class MultiAgentState(TypedDict, total=False):
    """Shared state for a bounded incident investigation."""

    incident: EvidenceAgentInput
    historical_knowledge: list[KnowledgeReference]
    historical_memories: list[RemediationMemoryReference]
    request_id: str | None

    evidence: EvidenceAgentOutput
    diagnosis: DiagnosisAgentOutput
    remediation: RemediationAgentOutput

    executed_agents: list[str]
    skipped_agents: list[str]
    agent_durations: dict[str, float]

    status: str
    failed_agent: str | None
    error: str | None


class MultiAgentSupervisor:
    """Coordinate specialized agents using deterministic routing."""

    def __init__(
        self,
        client: OllamaClient | None = None,
        evidence_agent: EvidenceAgent | None = None,
        diagnosis_agent: DiagnosisAgent | None = None,
        remediation_agent: RemediationAgent | None = None,
    ):
        self.client = (
            client if client is not None
            else OllamaClient()
        )

        self.evidence_agent = (
            evidence_agent if evidence_agent is not None
            else EvidenceAgent(client=self.client)
        )

        self.diagnosis_agent = (
            diagnosis_agent if diagnosis_agent is not None
            else DiagnosisAgent(client=self.client)
        )

        self.remediation_agent = (
            remediation_agent if remediation_agent is not None
            else RemediationAgent(client=self.client)
        )

        self.graph = self.build_graph()

    @staticmethod
    def record_execution(
        state: MultiAgentState,
        agent_name: str,
        start_time: float,
    ) -> dict:
        """Record attempted agent execution and duration."""

        duration = round(
            time.perf_counter() - start_time,
            3,
        )

        return {
            "executed_agents": [
                *state.get("executed_agents", []),
                agent_name,
            ],
            "agent_durations": {
                **state.get("agent_durations", {}),
                agent_name: duration,
            },
        }

    def record_failure(
        self,
        state: MultiAgentState,
        agent_name: str,
        start_time: float,
        error: Exception,
    ) -> dict:
        """Terminate safely without exposing raw model output."""

        logger.warning(
            "Multi-agent investigation failed | "
            "agent=%s | request_id=%s | error_type=%s",
            agent_name,
            state.get("request_id"),
            type(error).__name__,
        )

        return {
            **self.record_execution(
                state,
                agent_name,
                start_time,
            ),
            "status": "failed",
            "failed_agent": agent_name,
            "error": (
                f"{agent_name} could not produce "
                "a validated response."
            ),
        }

    def evidence_node(
        self,
        state: MultiAgentState,
    ) -> dict:
        """Execute the Evidence Analyst Agent."""

        agent_name = "evidence_agent"
        start_time = time.perf_counter()

        try:
            result = self.evidence_agent.run(
                state["incident"],
                request_id=state.get("request_id"),
            )

            validate_evidence_grounding(
                state["incident"],
                result,
            )

        except (LLMClientError, ValueError) as exc:
            return self.record_failure(
                state,
                agent_name,
                start_time,
                exc,
            )

        return {
            **self.record_execution(
                state,
                agent_name,
                start_time,
            ),
            "evidence": result,
        }


    def diagnosis_node(
        self,
        state: MultiAgentState,
    ) -> dict:
        """Execute the Diagnosis Agent."""

        agent_name = "diagnosis_agent"
        start_time = time.perf_counter()

        try:
            remaining_budget()

            diagnosis_memories = [
                DiagnosisMemoryReference.model_validate(
                    memory.model_dump(
                        exclude={"historical_resolution"}
                    )
                )
                for memory in state.get(
                    "historical_memories",
                    [],
                )
            ]

            agent_input = DiagnosisAgentInput(
                evidence=state["evidence"],
                historical_knowledge=state.get(
                    "historical_knowledge",
                    [],
                ),
                historical_memories=diagnosis_memories,
            )

            result = self.diagnosis_agent.run(
                agent_input,
                request_id=state.get("request_id"),
            )

            validate_diagnosis_references(
                state["evidence"],
                result,
            )

        except (LLMClientError, ValueError) as exc:
            return self.record_failure(
                state,
                agent_name,
                start_time,
                exc,
            )

        return {
            **self.record_execution(
                state,
                agent_name,
                start_time,
            ),
            "diagnosis": result,
        }



    def remediation_node(
        self,
        state: MultiAgentState,
    ) -> dict:
        """Execute the Remediation Agent."""

        agent_name = "remediation_agent"
        start_time = time.perf_counter()

        try:
            remaining_budget()

            validate_diagnosis_references(
                state["evidence"],
                state["diagnosis"],
            )

            remediation_memories = []

            if (
                state["evidence"].observations
                and state["diagnosis"].hypotheses
            ):
                remediation_memories = [
                    RemediationMemoryReference.model_validate(
                        memory.model_dump()
                    )
                    for memory in state.get(
                        "historical_memories",
                        [],
                    )
                ]

            agent_input = RemediationAgentInput(
                evidence=state["evidence"],
                diagnosis=state["diagnosis"],
                historical_knowledge=state.get(
                    "historical_knowledge",
                    [],
                ),
                historical_memories=remediation_memories,
            )

            result = self.remediation_agent.run(
                agent_input,
                request_id=state.get("request_id"),
            )

            validate_remediation_references(
                state["evidence"],
                state["diagnosis"],
                result,
            )

        except (LLMClientError, ValueError) as exc:
            return self.record_failure(
                state,
                agent_name,
                start_time,
                exc,
            )

        return {
            **self.record_execution(
                state,
                agent_name,
                start_time,
            ),
            "remediation": result,
        }

    @staticmethod
    def route_after_evidence(
        state: MultiAgentState,
    ) -> str:
        """Route validated evidence according to conflict status."""

        if state.get("status") == "failed":
            return "finalize"

        if has_potential_status_conflict(state["evidence"]):
            return "handle_conflict"

        return "diagnosis"


    @staticmethod
    def handle_conflict_node(
        state: MultiAgentState,
    ) -> dict:
        """Request verification without speculative diagnosis."""

        logger.warning(
            "Potential evidence conflict detected | "
            "request_id=%s | "
            "action=human_review_required",
            state.get("request_id") or "not_available",
        )

        diagnosis = DiagnosisAgentOutput(
            hypotheses=[],
            diagnostic_checks=[
                DiagnosticCheck(
                    check=(
                        "Verify the current operational status "
                        "and end-to-end availability of the "
                        "affected component."
                    ),
                    purpose=(
                        "Resolve competing operational status "
                        "reports before establishing a root cause."
                    ),
                    supporting_evidence_ids=[],
                ),
                DiagnosticCheck(
                    check=(
                        "Compare monitoring records, incident logs, "
                        "component identifiers and timestamps."
                    ),
                    purpose=(
                        "Determine whether the reports refer to "
                        "the same component, operational condition "
                        "and time period."
                    ),
                    supporting_evidence_ids=[],
                ),
                DiagnosticCheck(
                    check=(
                        "Escalate the unresolved evidence conflict "
                        "to an authorized human reviewer."
                    ),
                    purpose=(
                        "Obtain verified evidence before selecting "
                        "a root cause or considering remediation."
                    ),
                    supporting_evidence_ids=[],
                ),
            ],
        )

        validate_diagnosis_references(
            state["evidence"],
            diagnosis,
        )

        return {
            "diagnosis": diagnosis,
            "remediation": RemediationAgentOutput(
                suggestions=[]
            ),
        }


    @staticmethod
    def route_after_diagnosis(
        state: MultiAgentState,
    ) -> str:
        """Determine whether remediation is justified."""

        if state.get("status") == "failed":
            return "finalize"

        evidence = state["evidence"]
        diagnosis = state["diagnosis"]

        if not evidence.observations:
            return "skip_remediation"

        if not diagnosis.hypotheses:
            return "skip_remediation"

        return "remediation"

    @staticmethod
    def skip_remediation_node(
        state: MultiAgentState,
    ) -> dict:
        """Skip remediation when supporting evidence is absent."""

        return {
            "remediation": RemediationAgentOutput(
                suggestions=[]
            ),
            "skipped_agents": [
                *state.get("skipped_agents", []),
                "remediation_agent",
            ],
        }

    @staticmethod
    def finalize_node(
        state: MultiAgentState,
    ) -> dict:
        """Finalize execution status and skipped-agent tracking."""

        all_agents = [
            "evidence_agent",
            "diagnosis_agent",
            "remediation_agent",
        ]

        executed = state.get("executed_agents", [])

        skipped = [
            agent_name
            for agent_name in all_agents
            if agent_name not in executed
        ]

        if state.get("status") == "failed":
            return {
                "status": "failed",
                "skipped_agents": skipped,
                "remediation": RemediationAgentOutput(
                    suggestions=[]
                ),
            }

        return {
            "status": "completed",
            "skipped_agents": skipped,
            "failed_agent": None,
            "error": None,
        }

    def build_graph(self):
        """Construct and compile the bounded agent workflow."""

        graph = StateGraph(MultiAgentState)

        graph.add_node(
            "evidence",
            self.evidence_node,
        )

        graph.add_node(
            "diagnosis",
            self.diagnosis_node,
        )

        graph.add_node(
            "handle_conflict",
            self.handle_conflict_node,
        )

        graph.add_node(
            "remediation",
            self.remediation_node,
        )

        graph.add_node(
            "skip_remediation",
            self.skip_remediation_node,
        )

        graph.add_node(
            "finalize",
            self.finalize_node,
        )

        graph.add_edge(START, "evidence")

        graph.add_conditional_edges(
            "evidence",
            self.route_after_evidence,
            {
                "diagnosis": "diagnosis",
                "handle_conflict": "handle_conflict",
                "finalize": "finalize",
            },
        )

        graph.add_edge(
            "handle_conflict",
            "finalize",
        )
        graph.add_conditional_edges(
            "diagnosis",
            self.route_after_diagnosis,
            {
                "remediation": "remediation",
                "skip_remediation": "skip_remediation",
                "finalize": "finalize",
            },
        )

        graph.add_edge(
            "remediation",
            "finalize",
        )

        graph.add_edge(
            "skip_remediation",
            "finalize",
        )

        graph.add_edge("finalize", END)

        return graph.compile()


    def run(
        self,
        incident: EvidenceAgentInput,
        historical_knowledge: list[KnowledgeReference] | None = None,
        request_id: str | None = None,
        *,
        working_memory: WorkingMemory | None = None,
    ) -> MultiAgentState:
        """Run a new isolated multi-agent investigation."""

        remaining_budget()

        historical_memories = []

        if working_memory is not None:

            formatted_memory = (
                format_historical_memory_context(
                    working_memory
                )
            )

            memory_data = json.loads(formatted_memory)

            historical_memories = [
                RemediationMemoryReference.model_validate(
                    record
                )
                for record in memory_data["memories"]
            ]

        remaining_budget()

        initial_state: MultiAgentState = {
            "incident": incident.model_copy(deep=True),
            "historical_knowledge": [
                reference.model_copy(deep=True)
                for reference in (historical_knowledge or [])
            ],
            "historical_memories": historical_memories,
            "request_id": request_id,
            "executed_agents": [],
            "skipped_agents": [],
            "agent_durations": {},
            "status": "running",
            "failed_agent": None,
            "error": None,
        }

        logger.info(
            "Multi-agent investigation started | request_id=%s",
            request_id,
        )

        result = self.graph.invoke(
            initial_state,
            config={"recursion_limit": 10},
        )

        logger.info(
            "Multi-agent investigation finished | "
            "request_id=%s | status=%s | executed_agents=%s",
            request_id,
            result["status"],
            result["executed_agents"],
        )

        return result
