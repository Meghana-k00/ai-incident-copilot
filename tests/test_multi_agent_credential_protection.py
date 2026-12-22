"""Multi-agent credential protection integration."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src import llm_client
from src.agents import supervisor as supervisor_module

from src.agents.schemas import (
    EvidenceAgentInput,
    EvidenceAgentOutput,
    KnowledgeReference,
)

from src.credential_protection import (
    active_credential_protector,
    credential_protection_scope,
    protect_structured_answer,
)

from src.llm_client import (
    OllamaClient,
    LLMAdmissionError,
)


def test_nested_scope_reuse():

    with credential_protection_scope() as outer:

        outer.redact_text(
            "Password: DEMO_SCOPE_SECRET"
        )

        with credential_protection_scope(
            reuse_existing=True
        ) as inner:

            assert inner is outer

            assert inner.redact_known_text(
                "DEMO_SCOPE_SECRET"
            ) == "[REDACTED]"

    assert active_credential_protector() is None


def test_closed_scope_rejected():

    with credential_protection_scope() as protector:
        protector.redact_text(
            "Password: DEMO_CLOSED_SECRET"
        )

    with pytest.raises(RuntimeError):
        protector.redact_known_text(
            "DEMO_CLOSED_SECRET"
        )


def test_independent_scope_isolation():

    with credential_protection_scope() as first:

        first.redact_text(
            "Password: DEMO_ISOLATED_SECRET"
        )

        with credential_protection_scope() as second:

            assert second is not first

            assert second.redact_known_text(
                "DEMO_ISOLATED_SECRET"
            ) == "DEMO_ISOLATED_SECRET"

        assert active_credential_protector() is first


def test_scope_cleanup_after_exception():

    with pytest.raises(ValueError):

        with credential_protection_scope():
            raise ValueError("Synthetic failure")

    assert active_credential_protector() is None


def test_unsafe_prompt_blocked(monkeypatch):

    def forbidden_network(*args, **kwargs):
        pytest.fail("Unsafe prompt reached transport")

    monkeypatch.setattr(
        llm_client.urllib.request,
        "urlopen",
        forbidden_network,
    )

    with credential_protection_scope() as protector:

        protector.redact_text(
            "Password: DEMO_PROMPT_SECRET"
        )

        with pytest.raises(LLMAdmissionError):

            OllamaClient()._request(
                "Observed DEMO_PROMPT_SECRET",
                EvidenceAgentOutput,
            )


def test_structured_response_redacted():

    raw = json.dumps({
        "observations": [],
        "evidence_gaps": [
            "Credential: DEMO_STRUCTURED_SECRET",
        ],
        "suspicious_instruction_detected": False,
    })

    with credential_protection_scope():

        result = OllamaClient()._validate_structured_answer(
            raw,
            EvidenceAgentOutput,
            original_prompt="Synthetic investigation",
        )

    assert "DEMO_STRUCTURED_SECRET" not in str(result)
    assert "[REDACTED]" in str(result)


def test_normal_json_preserved():

    answer = '{ "observations": [], "evidence_gaps": ["Unknown"] }'

    with credential_protection_scope() as protector:

        assert protect_structured_answer(
            answer,
            protector,
        ) == answer


def test_malformed_credential_response_blocked():

    with credential_protection_scope() as protector:

        result = protect_structured_answer(
            "Password: DEMO_MALFORMED_SECRET",
            protector,
        )

    assert result == "INVALID_STRUCTURED_JSON"


def test_transport_response_protection(
    monkeypatch,
):

    captured = []

    def fake_urlopen(request, timeout=None):

        captured.append(
            json.loads(request.data.decode("utf-8"))
        )

        return nullcontext(object())

    monkeypatch.setattr(
        llm_client.urllib.request,
        "urlopen",
        fake_urlopen,
    )

    monkeypatch.setattr(
        llm_client,
        "read_bounded_response",
        lambda response: json.dumps({
            "done": True,
            "done_reason": "stop",
            "response": json.dumps({
                "observations": [],
                "evidence_gaps": [
                    "Observed DEMO_TRANSPORT_SECRET"
                ],
                "suspicious_instruction_detected": False,
            }),
        }).encode("utf-8"),
    )

    monkeypatch.setattr(
        llm_client,
        "inference_controller",
        SimpleNamespace(
            acquire=lambda: nullcontext()
        ),
    )

    with credential_protection_scope() as protector:

        protector.redact_text(
            "Credential: DEMO_TRANSPORT_SECRET"
        )

        result = OllamaClient()._request(
            "Investigate the authentication failure.",
            EvidenceAgentOutput,
        )

    assert len(captured) == 1
    assert "DEMO_TRANSPORT_SECRET" not in str(result)


def test_supervisor_memory_protection(
    monkeypatch,
):

    incident = EvidenceAgentInput(
        incident_title="Authentication failure",
        incident_description=(
            "Authentication requests failed. "
            "Credential: DEMO_INCIDENT_SECRET"
        ),
    )

    knowledge = [
        KnowledgeReference(
            document_id="runbook.md",
            text=(
                "Password: DEMO_KNOWLEDGE_SECRET. "
                "Historical value DEMO_MEMORY_SECRET"
            ),
        )
    ]

    memory_data = {
        "memories": [
            {
                "historical_reference": "M1",
                "service_name": "authentication",
                "historical_symptoms": (
                    "Earlier authentication failure"
                ),
                "historical_root_cause": (
                    "Historical configuration issue"
                ),
                "historical_resolution": (
                    "Client secret: DEMO_MEMORY_SECRET"
                ),
            }
        ]
    }

    original_incident = incident.model_dump()
    original_knowledge = knowledge[0].model_dump()

    monkeypatch.setattr(
        supervisor_module,
        "format_historical_memory_context",
        lambda memory: json.dumps(memory_data),
    )

    supervisor = supervisor_module.MultiAgentSupervisor(
        client=OllamaClient(),
    )

    captured = []

    def fake_invoke(state, config=None):

        assert active_credential_protector() is not None

        captured.append(state)

        return {
            "status": "completed",
            "executed_agents": [],
        }

    monkeypatch.setattr(
        supervisor,
        "graph",
        SimpleNamespace(invoke=fake_invoke),
    )

    supervisor.run(
        incident,
        historical_knowledge=knowledge,
        working_memory=object(),
    )

    assert len(captured) == 1

    for secret in (
        "DEMO_INCIDENT_SECRET",
        "DEMO_KNOWLEDGE_SECRET",
        "DEMO_MEMORY_SECRET",
    ):
        assert secret not in str(captured[0])

    assert "[REDACTED]" in str(captured[0])

    assert incident.model_dump() == original_incident

    assert (
        knowledge[0].model_dump()
        == original_knowledge
    )

    assert active_credential_protector() is None


def test_actual_multi_agent_graph(monkeypatch):

    from src.investigation import prepare_investigation

    from src.multi_agent_investigation import (
        generate_multi_agent_investigation_node,
    )

    secret = "DEMO_GRAPH_CREDENTIAL_SECRET"
    captured = []

    def fake_request(self, prompt, response_schema):

        assert active_credential_protector() is not None
        assert secret not in prompt

        captured.append(response_schema.__name__)

        if response_schema.__name__ == "EvidenceAgentOutput":

            body = {
                "observations": [
                    {
                        "evidence_id": "E1",
                        "observation": (
                            "Authentication requests failed."
                        ),
                        "source_excerpt": (
                            "Authentication requests failed."
                        ),
                    }
                ],
                "evidence_gaps": [
                    "Root cause not confirmed.",
                    f"Historical value {secret}",
                ],
                "suspicious_instruction_detected": False,
            }

        elif response_schema.__name__ == "DiagnosisAgentOutput":

            body = {
                "hypotheses": [
                    {
                        "hypothesis_id": "H1",
                        "hypothesis": (
                            "Authentication configuration "
                            "may be incorrect."
                        ),
                        "supporting_evidence_ids": ["E1"],
                        "verification_required": (
                            "Review authentication configuration."
                        ),
                    }
                ],
                "diagnostic_checks": [
                    {
                        "check": "Review authentication logs.",
                        "purpose": "Identify authentication errors.",
                        "supporting_evidence_ids": ["E1"],
                    }
                ],
            }

        elif response_schema.__name__ == "RemediationAgentOutput":

            body = {
                "suggestions": [],
            }

        else:
            pytest.fail("Unexpected structured schema")

        return {
            "done": True,
            "done_reason": "stop",
            "response": json.dumps(body),
        }

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        fake_request,
    )

    incident = {
        "id": 1,
        "title": "Authentication failure",
        "description": (
            "Authentication requests failed. "
            f"Credential: {secret}"
        ),
        "severity": "medium",
        "service_name": "authentication",
        "status": "open",
    }

    state = {
        "incident": incident,
        "context": prepare_investigation(incident),
        "model": "qwen2.5:3b",
        "retrieved_documents": [
            {
                "id": "runbook.md",
                "text": f"Historical credential: {secret}",
            }
        ],
    }

    result = generate_multi_agent_investigation_node(
        state
    )

    assert "EvidenceAgentOutput" in captured
    assert secret not in str(result)

    assert result["retrieved_documents"][0]["id"] == (
        "runbook.md"
    )

    assert active_credential_protector() is None



def test_expired_empty_scope_fresh_generation(
    monkeypatch,
):
    from contextvars import copy_context

    with credential_protection_scope() as previous:
        retained = copy_context()

    client = OllamaClient()
    used_protectors = []

    def fake_request(prompt, response_schema):

        current = active_credential_protector()

        assert current is not previous
        assert current is not None

        used_protectors.append(current)

        return {
            "done": True,
            "done_reason": "stop",
            "response": json.dumps({
                "observations": [],
                "evidence_gaps": [
                    "Credential: DEMO_REPLAY_RESPONSE_SECRET"
                ],
                "suspicious_instruction_detected": False,
            }),
        }

    monkeypatch.setattr(
        client,
        "_request",
        fake_request,
    )

    result = retained.run(
        client.generate_structured,
        "Investigate authentication failure.",
        EvidenceAgentOutput,
    )

    assert len(used_protectors) == 1

    assert (
        "DEMO_REPLAY_RESPONSE_SECRET"
        not in str(result)
    )

    assert "[REDACTED]" in str(result)

    assert used_protectors[0].scope_status() == (
        True,
        True,
    )

    assert previous.scope_status() == (
        True,
        False,
    )


def test_expired_sensitive_scope_blocks_generation(
    monkeypatch,
):
    from contextvars import copy_context

    with credential_protection_scope() as previous:

        previous.redact_text(
            "Password: DEMO_EXPIRED_SECRET"
        )

        retained = copy_context()

    # Repeated cleanup must not erase security metadata.
    previous.close()

    assert previous.scope_status() == (
        True,
        True,
    )

    client = OllamaClient()

    def forbidden_request(*args, **kwargs):
        pytest.fail(
            "Expired credential-bearing scope reached transport."
        )

    monkeypatch.setattr(
        client,
        "_request",
        forbidden_request,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="Credential protection",
    ):

        retained.run(
            client.generate_structured,
            "Investigate authentication failure.",
            EvidenceAgentOutput,
        )


def test_replay_prompt_with_new_credential_rejected(
    monkeypatch,
):
    from contextvars import copy_context

    with credential_protection_scope():
        retained = copy_context()

    client = OllamaClient()

    def forbidden_request(*args, **kwargs):
        pytest.fail(
            "New replay credential reached transport."
        )

    monkeypatch.setattr(
        client,
        "_request",
        forbidden_request,
    )

    with pytest.raises(
        LLMAdmissionError,
        match="Credential protection",
    ):

        retained.run(
            client.generate_structured,
            "Password: DEMO_NEW_REPLAY_SECRET",
            EvidenceAgentOutput,
        )


def test_new_investigation_does_not_reuse_closed_scope():

    from contextvars import copy_context

    with credential_protection_scope() as previous:

        previous.redact_text(
            "Password: DEMO_PREVIOUS_SECRET"
        )

        retained = copy_context()

    def start_new():

        with credential_protection_scope(
            reuse_existing=True
        ) as current:

            assert current is not previous

            assert current.scope_status() == (
                False,
                False,
            )

            assert current.redact_known_text(
                "DEMO_PREVIOUS_SECRET"
            ) == "DEMO_PREVIOUS_SECRET"

    retained.run(start_new)


def test_concurrent_expired_empty_scopes_are_isolated(
    monkeypatch,
):
    from contextvars import copy_context
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    with credential_protection_scope() as previous:

        contexts = [
            copy_context()
            for _ in range(3)
        ]

    protectors = []
    lock = Lock()

    def fake_request(self, prompt, response_schema):

        current = active_credential_protector()

        assert current is not previous
        assert current is not None

        with lock:
            protectors.append(current)

        return {
            "done": True,
            "done_reason": "stop",
            "response": json.dumps({
                "observations": [],
                "evidence_gaps": [
                    "Root cause not verified."
                ],
                "suspicious_instruction_detected": False,
            }),
        }

    monkeypatch.setattr(
        OllamaClient,
        "_request",
        fake_request,
    )

    def replay(context):

        return context.run(
            OllamaClient().generate_structured,
            "Investigate authentication failure.",
            EvidenceAgentOutput,
        )

    with ThreadPoolExecutor(max_workers=3) as executor:

        futures = [
            executor.submit(replay, context)
            for context in contexts
        ]

        results = [
            future.result(timeout=20)
            for future in futures
        ]

    assert len(results) == 3
    assert len(protectors) == 3

    assert len({
        id(protector)
        for protector in protectors
    }) == 3

    assert all(
        protector.scope_status()[0]
        for protector in protectors
    )
