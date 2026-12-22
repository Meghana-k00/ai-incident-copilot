"""Evaluation-only diagnosis knowledge budget selection."""

from src.execution_budget import remaining_budget
from src.llm_client import LLMContextBudgetError
from src.agents.schemas import DiagnosisAgentInput


def select_budgeted_knowledge(
    agent_input,
    *,
    build_prompt,
    validate_context_budget,
):
    """Retain the largest ranked document prefix that fits.

    Preserve current evidence and historical memory.

    Non-budget exceptions propagate unchanged. If even the
    zero-document input exceeds the budget, the existing
    context budget error is propagated.

    This function does not execute model inference.
    """

    if not isinstance(agent_input, DiagnosisAgentInput):
        raise TypeError("Invalid diagnosis agent input.")

    if not callable(build_prompt):
        raise TypeError("Prompt builder must be callable.")

    if not callable(validate_context_budget):
        raise TypeError("Context validator must be callable.")

    documents = tuple(agent_input.historical_knowledge)
    attempts = []

    for count in range(len(documents), -1, -1):

        remaining_budget()

        candidate = agent_input.model_copy(
            update={
                "historical_knowledge": list(documents[:count])
            }
        )

        prompt = build_prompt(candidate)

        if not isinstance(prompt, str):
            raise TypeError("Prompt builder must return text.")

        try:
            validate_context_budget(prompt)

        except LLMContextBudgetError:

            attempts.append({
                "document_count": count,
                "guard_result": "rejected",
                "prompt_characters": len(prompt),
            })

            if count == 0:
                raise

            continue

        attempts.append({
            "document_count": count,
            "guard_result": "accepted",
            "prompt_characters": len(prompt),
        })

        remaining_budget()

        return candidate, {
            "original_document_count": len(documents),
            "retained_document_count": count,
            "excluded_document_count": len(documents) - count,
            "retained_document_ids": [
                item.document_id
                for item in documents[:count]
            ],
            "excluded_document_ids": [
                item.document_id
                for item in documents[count:]
            ],
            "attempts": attempts,
            "current_evidence_preserved": (
                candidate.evidence == agent_input.evidence
            ),
            "historical_memory_preserved": (
                candidate.historical_memories
                == agent_input.historical_memories
            ),
            "production_configuration_changed": False,
        }

    raise RuntimeError("Unexpected knowledge selection state.")
