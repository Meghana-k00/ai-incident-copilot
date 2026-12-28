"""Deterministic supervisor for multi-agent investigations."""

import logging
from src.credential_protection import (
    credential_protection_scope,
)
import time
import json

from typing import Callable, TypedDict

from langgraph.graph import StateGraph, START, END

from src.agents.evidence_agent import EvidenceAgent
from src.agents.diagnosis_agent import DiagnosisAgent
from src.agents.remediation_agent import RemediationAgent
from src.agents.conflict_detection import (
    has_potential_status_conflict,
)
from src.response_grounding import (
    has_validated_monitoring_access_discrepancy,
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
    LLMAdmissionError,
)
from src.memory import (
    WorkingMemory,
    format_historical_memory_context,
)

from src.execution_budget import remaining_budget
from src.model_router import (
    ModelRouter,
    RoutingPolicy,
    get_model_capability,
    RuntimeSnapshot,
    RuntimeDiscoveryError,
    MacOSRuntimeSnapshotProvider,
    AgentType,
    RoutingRequest,
    RoutingStatus,
)
from src.model_router import (
    FallbackPolicy,
    RoutingMode,
    PrimaryFailureProvenance,
)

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




from contextvars import ContextVar
from functools import wraps
from src.model_router import FallbackAttemptController


_investigation_fallback_controller = ContextVar(
    "investigation_fallback_controller",
    default=None,
)


def _with_investigation_fallback(method):
    """Create and release one controller per investigation."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        policy = self.fallback_policy

        controller = (
            FallbackAttemptController(policy)
            if policy.enabled
            else None
        )

        token = _investigation_fallback_controller.set(
            (self, controller)
        )

        try:
            return method(self, *args, **kwargs)
        finally:
            _investigation_fallback_controller.reset(token)

    return wrapped



from src.llm_client import (
    StructuredRepairPolicy,
    StructuredRepairController,
    _structured_repair_scope,
)
from src.llm_client import (
    _StructuredRepairLifetime,
    _structured_repair_scope_is_closed,
)


class MultiAgentSupervisor:
    """Coordinate specialized agents using deterministic routing."""

    def __init__(
        self,
        client: OllamaClient | None = None,
        evidence_agent: EvidenceAgent | None = None,
        diagnosis_agent: DiagnosisAgent | None = None,
        remediation_agent: RemediationAgent | None = None,
        *,
        fallback_policy: FallbackPolicy | None = None,
        routing_policy: RoutingPolicy | None = None,
        runtime_snapshot_provider: Callable[[], RuntimeSnapshot] | None = None,
    ):
        if fallback_policy is not None and type(
            fallback_policy
        ) is not FallbackPolicy:
            raise TypeError("Invalid supervisor fallback policy.")

        self._fallback_policy = (
            fallback_policy
            if fallback_policy is not None
            else FallbackPolicy()
        )

        if self._fallback_policy.enabled:
            if (
                routing_policy is None
                or routing_policy.mode is not RoutingMode.EXPERIMENTAL
            ):
                raise ValueError(
                    "Enabled fallback requires experimental routing."
                )

        if (
            routing_policy is not None
            and not isinstance(routing_policy, RoutingPolicy)
        ):
            raise TypeError("Invalid supervisor routing policy.")

        if (
            runtime_snapshot_provider is not None
            and not callable(runtime_snapshot_provider)
        ):
            raise TypeError("Invalid runtime snapshot provider.")

        if (
            routing_policy is None
            and runtime_snapshot_provider is not None
        ):
            raise ValueError("Runtime provider requires routing configuration.")

        self.runtime_snapshot_provider = (
            runtime_snapshot_provider
            if runtime_snapshot_provider is not None
            else MacOSRuntimeSnapshotProvider()
            if routing_policy is not None
            else None
        )

        self.routing_policy = routing_policy
        self.model_router = (
            ModelRouter(policy=routing_policy)
            if routing_policy is not None
            else None
        )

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

    def get_runtime_snapshot(self) -> RuntimeSnapshot:
        """Obtain fresh runtime metadata for configured routing."""

        if self.model_router is None:
            raise RuntimeError(
                "Supervisor model routing is not configured."
            )

        if self.runtime_snapshot_provider is None:
            raise RuntimeDiscoveryError(
                "Runtime snapshot provider is unavailable."
            )

        snapshot = self.runtime_snapshot_provider()

        if not isinstance(snapshot, RuntimeSnapshot):
            raise RuntimeDiscoveryError(
                "Runtime provider returned an invalid snapshot."
            )

        return snapshot

    def build_model_client(
        self,
        model: str,
    ) -> OllamaClient:
        """Construct a registered model client without inference."""

        capability = get_model_capability(model)

        if self.model_router is None:
            raise RuntimeError(
                "Supervisor model routing is not configured."
            )

        if type(self.client) is not OllamaClient:
            raise TypeError(
                "Model-specific construction requires "
                "a standard OllamaClient."
            )

        if self.client.num_ctx > capability.supported_context:
            raise ValueError(
                "Client context exceeds registered model capability."
            )

        if self.client.model == capability.model:
            return self.client

        return OllamaClient(
            model=capability.model,
            base_url=self.client.base_url,
            timeout=self.client.timeout,
            max_retries=self.client.max_retries,
            num_predict=self.client.num_predict,
            num_ctx=self.client.num_ctx,
        )

    def build_guarded_model_client(
        self,
        agent: AgentType,
    ) -> OllamaClient:
        """Construct an isolated client with routing admission."""

        if self.model_router is None:
            raise LLMAdmissionError(
                "Supervisor model routing is not configured."
            )

        router = self.model_router
        request = RoutingRequest(agent=agent)

        def log_decision(
            event: str,
            status: str,
            reason: str,
            model: str | None,
            started_at: float,
        ) -> None:
            duration_ms = (
                time.perf_counter() - started_at
            ) * 1000

            logger.log(
                logging.INFO
                if status == "selected"
                else logging.WARNING,
                "Model routing | event=%s | agent=%s | "
                "mode=%s | model=%s | status=%s | "
                "reason=%s | duration_ms=%.3f",
                event,
                agent.value,
                router.policy.mode.value,
                model or "none",
                status,
                reason,
                duration_ms,
            )

        selection_started = time.perf_counter()
        selection = router.select(request)

        log_decision(
            "policy_selection",
            selection.status.value,
            selection.reason.value,
            selection.selected_model,
            selection_started,
        )

        if selection.status is not RoutingStatus.SELECTED:
            raise LLMAdmissionError(
                f"Model selection rejected: {selection.reason.value}."
            )

        candidate = self.build_model_client(
            selection.selected_model,
        )

        if candidate.base_url != "http://localhost:11434":
            log_decision(
                "client_construction",
                "rejected",
                "invalid_endpoint",
                selection.selected_model,
                selection_started,
            )

            raise LLMAdmissionError(
                "Routed inference requires the local Ollama endpoint."
            )

        if self.client.admission_guard is not None:
            log_decision(
                "client_construction",
                "rejected",
                "existing_admission_guard",
                selection.selected_model,
                selection_started,
            )

            raise LLMAdmissionError(
                "Existing admission guard cannot be replaced."
            )

        expected_model = candidate.model
        expected_context = candidate.num_ctx
        expected_output = candidate.num_predict

        def admission_guard(prompt: str) -> None:
            started_at = time.perf_counter()

            def reject(
                reason: str,
                message: str,
                *,
                resource_failure: str | None = None,
            ) -> None:
                log_decision(
                    "runtime_admission",
                    "rejected",
                    reason,
                    expected_model,
                    started_at,
                )

                raise LLMAdmissionError(
                    message,
                    reason=reason,
                    resource_failure=resource_failure,
                )
            def validate_configuration() -> None:
                if repair_scope is not None:
                    if (
                        (_structured_repair_scope.get() is not repair_scope or _structured_repair_scope_is_closed(repair_scope))
                        or self.fallback_policy.enabled
                    ):
                        reject(
                            "configuration_changed",
                            "Structured repair scope changed.",
                        )

                if (
                    guarded_client.model != expected_model
                    or guarded_client.base_url
                    != "http://localhost:11434"
                    or guarded_client.num_ctx != expected_context
                    or guarded_client.num_predict != expected_output
                ):
                    reject(
                        "configuration_changed",
                        "Routed client configuration changed.",
                    )

                if self.model_router is not router:
                    reject(
                        "configuration_changed",
                        "Supervisor routing configuration changed.",
                    )

            validate_configuration()

            try:
                snapshot = self.get_runtime_snapshot()
                from src.llm_client import observe_runtime_resource_snapshot
                observe_runtime_resource_snapshot(snapshot)

            except RuntimeDiscoveryError as exc:
                log_decision(
                    "runtime_admission",
                    "rejected",
                    "runtime_discovery_unavailable",
                    expected_model,
                    started_at,
                )

                raise LLMAdmissionError(
                    "Runtime discovery unavailable.",
                    reason="runtime_discovery_unavailable",
                ) from exc
            validate_configuration()

            decision = router.select_eligible(
                request,
                prompt,
                snapshot,
                num_ctx=expected_context,
                num_predict=expected_output,
            )

            if decision.status is not RoutingStatus.SELECTED:
                reject(
                    decision.reason.value,
                    f"Routing admission rejected: {decision.reason.value}.",
                    resource_failure=(
                        decision.resource_failure.value
                        if decision.resource_failure is not None
                        else None
                    ),
                )
            if decision.selected_model != expected_model:
                reject(
                    "routing_candidate_changed",
                    "Routing candidate changed before inference.",
                )

            validate_configuration()

            log_decision(
                "runtime_admission",
                "selected",
                decision.reason.value,
                expected_model,
                started_at,
            )

        repair_scope = _structured_repair_scope.get()

        if repair_scope is not None:
            if (
                repair_scope[0] is not self
                or self.fallback_policy.enabled
            ):
                repair_scope = None

        effective_guard = admission_guard

        if (
            self.fallback_policy.enabled
            and agent is AgentType.DIAGNOSIS
            and expected_model == "qwen2.5:1.5b"
        ):
            provenance = PrimaryFailureProvenance(
                admission_guard
            )
            effective_guard = provenance.admission_guard

        guarded_client = OllamaClient(
            model=expected_model,
            base_url=candidate.base_url,
            timeout=candidate.timeout,
            max_retries=candidate.max_retries,
            num_predict=expected_output,
            num_ctx=expected_context,
            admission_guard=effective_guard,
        )

        if repair_scope is not None:
            guarded_client._repair_scope_binding = repair_scope
            if repair_scope is not None:
                guarded_client._repair_guard_binding = (
                    guarded_client.admission_guard
                )

        return guarded_client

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

    def get_evidence_agent(self) -> EvidenceAgent:
        """Resolve the evidence agent for the configured routing mode."""

        if self.model_router is None:
            return self.evidence_agent

        if (
            type(self.evidence_agent) is not EvidenceAgent
            or self.evidence_agent.client is not self.client
        ):
            raise LLMAdmissionError(
                "Custom evidence agents are not supported "
                "by configured routing."
            )

        client = self.build_guarded_model_client(
            AgentType.EVIDENCE,
        )

        return EvidenceAgent(client=client)

    def evidence_node(
        self,
        state: MultiAgentState,
    ) -> dict:
        """Execute the Evidence Analyst Agent."""

        agent_name = "evidence_agent"
        start_time = time.perf_counter()

        try:
            evidence_agent = self.get_evidence_agent()
            result = evidence_agent.run(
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


    def get_diagnosis_agent(self) -> DiagnosisAgent:
        """Resolve the diagnosis agent for configured routing."""

        if self.model_router is None:
            return self.diagnosis_agent

        if (
            type(self.diagnosis_agent) is not DiagnosisAgent
            or self.diagnosis_agent.client is not self.client
        ):
            raise LLMAdmissionError(
                "Custom diagnosis agents are not supported "
                "by configured routing."
            )

        client = self.build_guarded_model_client(
            AgentType.DIAGNOSIS,
        )

        return DiagnosisAgent(client=client)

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

            diagnosis_agent = self.get_diagnosis_agent()


            recovery_arguments = {}

            controller = (
                self.get_investigation_fallback_controller()
            )

            if controller is not None:
                from functools import partial

                recovery_arguments["structured_generator"] = (
                    partial(
                        self.execute_diagnosis_with_recovery,
                        diagnosis_agent.client,
                        controller,
                    )
                )

            result = diagnosis_agent.run(
                agent_input,
                request_id=state.get("request_id"),
                **recovery_arguments,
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



    def get_remediation_agent(self) -> RemediationAgent:
        """Resolve the remediation agent for configured routing."""

        if self.model_router is None:
            return self.remediation_agent

        if (
            type(self.remediation_agent) is not RemediationAgent
            or self.remediation_agent.client is not self.client
        ):
            raise LLMAdmissionError(
                "Custom remediation agents are not supported "
                "by configured routing."
            )

        client = self.build_guarded_model_client(
            AgentType.REMEDIATION,
        )

        return RemediationAgent(client=client)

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

            remediation_agent = self.get_remediation_agent()
            result = remediation_agent.run(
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

        if has_validated_monitoring_access_discrepancy(
            state.get("incident"),
            state["evidence"],
        ):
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

        if (
            not has_potential_status_conflict(state["evidence"])
            and has_validated_monitoring_access_discrepancy(
                state.get("incident"),
                state["evidence"],
            )
        ):
            remaining_budget()

            diagnosis = DiagnosisAgentOutput(
                hypotheses=[],
                diagnostic_checks=[
                    DiagnosticCheck(
                        check=(
                            "Verify monitoring availability and end-user "
                            "accessibility separately using non-destructive "
                            "end-to-end checks."
                        ),
                        purpose=(
                            "Monitoring availability and end-user "
                            "accessibility can describe different access "
                            "paths or operational conditions. "
                            "This is a potential discrepancy, "
                            "not a proven contradiction."
                        ),
                        supporting_evidence_ids=[],
                    ),
                    DiagnosticCheck(
                        check=(
                            "Compare component identifiers, monitoring "
                            "records, affected access paths and incident "
                            "timestamps."
                        ),
                        purpose=(
                            "Determine whether both reports refer to the "
                            "same component, time period and access path "
                            "before establishing a root cause."
                        ),
                        supporting_evidence_ids=[],
                    ),
                    DiagnosticCheck(
                        check=(
                            "Request authorized human review of the "
                            "unresolved evidence discrepancy."
                        ),
                        purpose=(
                            "Obtain verified current evidence before "
                            "selecting a root cause or considering "
                            "remediation."
                        ),
                        supporting_evidence_ids=[],
                    ),
                ],
            )

            validate_diagnosis_references(
                state["evidence"],
                diagnosis,
            )

            remaining_budget()

            return {
                "diagnosis": diagnosis,
                "remediation": RemediationAgentOutput(
                    suggestions=[]
                ),
            }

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


    @_with_investigation_fallback
    def run(
        self,
        incident: EvidenceAgentInput,
        historical_knowledge: list[KnowledgeReference] | None = None,
        request_id: str | None = None,
        *,
        working_memory: WorkingMemory | None = None,
        repair_policy: StructuredRepairPolicy | None = None,
    ) -> MultiAgentState:
        """Run a new isolated multi-agent investigation."""

        with credential_protection_scope(reuse_existing=True) as protector:

            remaining_budget()

            memory_records = []

            if working_memory is not None:

                formatted_memory = (
                    format_historical_memory_context(
                        working_memory
                    )
                )

                memory_data = json.loads(formatted_memory)
                memory_records = memory_data["memories"]

            references = list(historical_knowledge or [])

            original_input = {
                "incident": incident.model_dump(),
                "knowledge": [
                    reference.model_dump()
                    for reference in references
                ],
                "memories": memory_records,
            }

            protected = protector.redact_payload(
                original_input
            )

            if protected["incident"] == original_input["incident"]:
                safe_incident = incident.model_copy(deep=True)
            else:
                safe_incident = EvidenceAgentInput.model_validate(
                    protected["incident"]
                )

            safe_knowledge = []

            for reference, original, sanitized in zip(
                references,
                original_input["knowledge"],
                protected["knowledge"],
            ):
                if original == sanitized:
                    safe_knowledge.append(
                        reference.model_copy(deep=True)
                    )
                else:
                    safe_knowledge.append(
                        KnowledgeReference.model_validate(
                            sanitized
                        )
                    )

            historical_memories = [
                RemediationMemoryReference.model_validate(
                    record
                )
                for record in protected["memories"]
            ]

            remaining_budget()

            initial_state: MultiAgentState = {
                "incident": safe_incident,
                "historical_knowledge": safe_knowledge,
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

            if repair_policy is not None:
                if type(repair_policy) is not StructuredRepairPolicy:
                    raise TypeError("Invalid investigation repair policy.")

            repair_controller = None

            if repair_policy is not None and repair_policy.enabled:
                if self.fallback_policy.enabled:
                    raise ValueError(
                        "Structured repair and model fallback "
                        "cannot be enabled together."
                    )

                repair_controller = StructuredRepairController(
                    repair_policy
                )

            repair_scope = (
                _StructuredRepairLifetime(self, repair_controller)
                if repair_controller is not None
                else None
            )

            repair_token = _structured_repair_scope.set(
                repair_scope
            )

            try:
                result = self.graph.invoke(
                    initial_state,
                    config={"recursion_limit": 10},
                )

            finally:

                closing_scope = _structured_repair_scope.get()

                if isinstance(
                    closing_scope,
                    _StructuredRepairLifetime,
                ):
                    closing_scope.close()
                _structured_repair_scope.reset(repair_token)

            logger.info(
                "Multi-agent investigation finished | "
                "request_id=%s | status=%s | executed_agents=%s",
                request_id,
                result["status"],
                result["executed_agents"],
            )

            return result


    @property
    def fallback_policy(self) -> FallbackPolicy:
        """Read-only experimental recovery configuration."""
        return self._fallback_policy


    def get_primary_failure_provenance(
        self,
        client: OllamaClient,
    ) -> PrimaryFailureProvenance | None:
        """Retrieve provenance from an eligible guarded client."""

        if not self.fallback_policy.enabled:
            return None

        if type(client) is not OllamaClient:
            return None

        if (
            client.model != "qwen2.5:1.5b"
            or client.base_url != "http://localhost:11434"
        ):
            return None

        guard = client.admission_guard

        if guard is None:
            return None

        owner = getattr(guard, "__self__", None)

        if type(owner) is not PrimaryFailureProvenance:
            return None

        if guard != owner.admission_guard:
            return None

        return owner


    def execute_diagnosis_with_recovery(
        self,
        primary_client: OllamaClient,
        controller,
        prompt: str,
        response_schema,
        agent_name: str = "diagnosis",
        request_id: str | None = None,
    ):
        """Execute diagnosis with verified pre-inference recovery."""

        from src.model_router import (
            FallbackAttemptController,
            FallbackExecutionError,
            execute_verified_recovery,
        )
        from src.execution_budget import remaining_budget

        if type(primary_client) is not OllamaClient:
            raise TypeError("Invalid diagnosis client.")

        if type(controller) is not FallbackAttemptController:
            raise TypeError("Invalid fallback controller.")

        provenance = self.get_primary_failure_provenance(
            primary_client
        )

        router = self.model_router
        policy = self.fallback_policy

        def generate_primary():
            return primary_client.generate_structured(
                prompt,
                response_schema,
                agent_name=agent_name,
                request_id=request_id,
            )

        if (
            provenance is None
            or router is None
            or not policy.enabled
        ):
            return generate_primary()

        if controller._policy is not policy:
            raise FallbackExecutionError(
                "Diagnosis fallback policy mismatch."
            )

        try:
            if remaining_budget() is None:
                return generate_primary()

            try:
                return generate_primary()

            except LLMAdmissionError as primary_error:
                if (
                    self.model_router is not router
                    or self.fallback_policy is not policy
                ):
                    raise

                try:
                    return execute_verified_recovery(
                        provenance=provenance,
                        request=RoutingRequest(
                            agent=AgentType.DIAGNOSIS
                        ),
                        mode=RoutingMode.EXPERIMENTAL,
                        policy=policy,
                        primary_client=primary_client,
                        snapshot_provider=self.get_runtime_snapshot,
                        controller=controller,
                        error=primary_error,
                        prompt=prompt,
                        response_schema=response_schema,
                        agent_name=agent_name,
                        request_id=request_id,
                    )

                except FallbackExecutionError:
                    raise primary_error from None

        finally:
            provenance.invalidate()


    def get_investigation_fallback_controller(
        self,
    ) -> FallbackAttemptController | None:
        """Return recovery state owned by this investigation."""

        scope = _investigation_fallback_controller.get()

        if scope is None:
            return None

        owner, controller = scope

        if owner is not self:
            return None

        if controller is None:
            return None

        if controller._policy is not self.fallback_policy:
            return None

        return controller


    def run_with_performance(
        self,
        *args,
        max_performance_records=256,
        **kwargs,
    ):
        """Run an investigation with isolated performance monitoring."""

        from src.llm_client import (
            monitor_investigation_performance,
        )

        with monitor_investigation_performance(
            max_records=max_performance_records,
        ) as session:

            result = self.run(
                *args,
                **kwargs,
            )

        return result, session.report
