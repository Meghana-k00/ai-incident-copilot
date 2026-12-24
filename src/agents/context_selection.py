"""Bounded historical knowledge selection for investigation agents."""

import logging

from dataclasses import dataclass

from src.agents.schemas import (
    DiagnosisAgentInput,
    RemediationAgentInput,
)

from src.execution_budget import remaining_budget
from src.llm_client import LLMContextBudgetError


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentContextSelection:
    """A validated prompt and historical knowledge selection counts."""

    prompt: str
    original_document_count: int
    retained_document_count: int

    @property
    def excluded_document_count(self) -> int:
        return (
            self.original_document_count
            - self.retained_document_count
        )


def select_budgeted_agent_prompt(
    agent_input,
    *,
    build_prompt,
    validate_context_budget,
) -> AgentContextSelection:
    """Retain the largest ranked document prefix that fits.

    Current evidence, diagnosis and historical memory remain
    unchanged. Only historical knowledge documents may be removed.
    """

    if not isinstance(
        agent_input,
        (DiagnosisAgentInput, RemediationAgentInput),
    ):
        raise TypeError("Invalid agent context input.")

    if not callable(build_prompt):
        raise TypeError("Prompt builder must be callable.")

    if not callable(validate_context_budget):
        raise TypeError("Context validator must be callable.")

    documents = tuple(agent_input.historical_knowledge)

    original_count = len(documents)

    for count in range(original_count, -1, -1):

        remaining_budget()

        if count == original_count:
            candidate = agent_input
        else:
            candidate = agent_input.model_copy(
                update={
                    "historical_knowledge": list(
                        documents[:count]
                    ),
                },
            )

        prompt = build_prompt(candidate)

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Invalid generated agent prompt.")

        try:
            validate_context_budget(prompt)

        except LLMContextBudgetError:

            if count == 0:
                raise

            continue

        remaining_budget()

        return AgentContextSelection(
            prompt=prompt,
            original_document_count=original_count,
            retained_document_count=count,
        )

    raise RuntimeError("Unexpected agent context selection state.")


def build_budgeted_agent_prompt(
    agent_input,
    *,
    build_prompt,
    client,
) -> str:
    """Apply selection for clients with a concrete budget validator.

    Existing injected test clients may implement only the generation
    interface. The actual Ollama transport retains its own mandatory
    context validation independently of this selection step.
    """

    validator_method = getattr(
        type(client),
        "validate_context_budget",
        None,
    )

    if (
        not agent_input.historical_knowledge
        or not callable(validator_method)
    ):
        return build_prompt(agent_input)

    selection = select_budgeted_agent_prompt(
        agent_input,
        build_prompt=build_prompt,
        validate_context_budget=client.validate_context_budget,
    )

    if selection.excluded_document_count:

        logger.info(
            "Agent knowledge context reduced | "
            "original_documents=%d | retained_documents=%d | "
            "excluded_documents=%d",
            selection.original_document_count,
            selection.retained_document_count,
            selection.excluded_document_count,
        )

    return selection.prompt
