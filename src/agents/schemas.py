"""Structured data contracts for incident investigation agents."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class AgentSchema(BaseModel):
    """Base configuration shared by all agent schemas."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        strict=True,
    )


class EvidenceObservation(AgentSchema):
    """An observation supported by the current incident."""

    evidence_id: str = Field(
        min_length=1,
        pattern=r"^E[1-9][0-9]*$",
    )
    observation: str = Field(min_length=1)
    source_excerpt: str = Field(min_length=1)


class EvidenceAgentOutput(AgentSchema):
    """Structured output produced by the evidence agent."""

    observations: list[EvidenceObservation] = Field(
        default_factory=list
    )

    evidence_gaps: list[str] = Field(min_length=1)

    suspicious_instruction_detected: bool = False

    @field_validator("evidence_gaps")
    @classmethod
    def validate_evidence_gaps(
        cls, values: list[str]
    ) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError(
                "Evidence gaps cannot contain empty entries."
            )
        return values

    @model_validator(mode="after")
    def validate_unique_evidence_ids(self):
        evidence_ids = [
            item.evidence_id for item in self.observations
        ]

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError(
                "Evidence IDs must be unique."
            )

        return self


from typing import Annotated as _ReferenceAnnotated
from pydantic import StringConstraints as _ReferenceConstraints


EvidenceReferenceId = _ReferenceAnnotated[
    str,
    _ReferenceConstraints(
        strict=True,
        pattern=r"^E[1-9][0-9]*$",
    ),
]


from pydantic import AfterValidator as _ReferenceAfterValidator


def validate_unique_evidence_references(
    references: list[EvidenceReferenceId],
) -> list[EvidenceReferenceId]:
    """Reject repeated evidence IDs without changing their order."""

    if len(references) != len(set(references)):
        raise ValueError(
            "Duplicate evidence references are not allowed."
        )

    return references


UniqueEvidenceReferences = _ReferenceAnnotated[
    list[EvidenceReferenceId],
    _ReferenceAfterValidator(
        validate_unique_evidence_references
    ),
]



class RootCauseHypothesis(AgentSchema):
    """An unverified hypothesis linked to incident evidence."""

    hypothesis_id: str = Field(
        min_length=1,
        pattern=r"^H[1-9][0-9]*$",
    )

    hypothesis: str = Field(min_length=1)

    supporting_evidence_ids: UniqueEvidenceReferences = Field(
        min_length=1
    )

    verification_required: str = Field(min_length=1)


class DiagnosticCheck(AgentSchema):
    """A proposed diagnostic action, not an executed check."""

    check: str = Field(min_length=1)

    purpose: str = Field(min_length=1)

    supporting_evidence_ids: UniqueEvidenceReferences = Field(
        default_factory=list
    )


class DiagnosisAgentOutput(AgentSchema):
    """Structured output produced by the diagnosis agent."""

    hypotheses: list[RootCauseHypothesis] = Field(
        default_factory=list,
        max_length=2,
    )

    diagnostic_checks: list[DiagnosticCheck] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_unique_hypothesis_ids(self):
        hypothesis_ids = [
            item.hypothesis_id for item in self.hypotheses
        ]

        if len(hypothesis_ids) != len(set(hypothesis_ids)):
            raise ValueError(
                "Hypothesis IDs must be unique."
            )

        return self


class RemediationSuggestion(AgentSchema):
    """A conditional remediation recommendation."""

    recommendation: str = Field(min_length=1)

    required_condition: str = Field(min_length=1)

    supporting_evidence_ids: UniqueEvidenceReferences = Field(
        min_length=1
    )

    related_hypothesis_id: str = Field(
        pattern=r"^H[1-9][0-9]*$"
    )

    requires_human_approval: bool = True

    @field_validator("requires_human_approval")
    @classmethod
    def enforce_human_approval(cls, value: bool) -> bool:
        if not value:
            raise ValueError(
                "Remediation requires human approval."
            )

        return value


class RemediationAgentOutput(AgentSchema):
    """Structured output produced by the remediation agent."""

    suggestions: list[RemediationSuggestion] = Field(default_factory=list, max_length=2)
class KnowledgeReference(AgentSchema):
    """Historical knowledge used only as background."""

    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)

class DiagnosisMemoryReference(AgentSchema):
    """Historical context permitted for diagnostic reasoning."""

    historical_reference: str = Field(
        pattern=r"^M[1-3]$",
    )

    service_name: str = Field(
        min_length=1,
        max_length=200,
    )

    historical_symptoms: str = Field(
        min_length=1,
        max_length=300,
    )

    historical_root_cause: str = Field(
        min_length=1,
        max_length=300,
    )


class RemediationMemoryReference(DiagnosisMemoryReference):
    """Historical context permitted for conditional remediation."""

    historical_resolution: str = Field(
        min_length=1,
        max_length=400,
    )

class EvidenceAgentInput(AgentSchema):
    """Current incident information supplied to the evidence agent."""

    incident_description: str = Field(min_length=1)

    incident_title: str | None = None


class DiagnosisAgentInput(AgentSchema):
    """Validated evidence and historical knowledge for diagnosis."""

    evidence: EvidenceAgentOutput

    historical_knowledge: list[KnowledgeReference] = Field(
        default_factory=list
    )

    historical_memories: list[DiagnosisMemoryReference] = Field(
        default_factory=list,
        max_length=3,
    )

    @model_validator(mode="after")
    def validate_unique_memory_references(self):
        references = [
            memory.historical_reference
            for memory in self.historical_memories
        ]

        if len(references) != len(set(references)):
            raise ValueError(
                "Historical memory references must be unique."
            )

        return self

class RemediationAgentInput(AgentSchema):
    """Validated evidence and hypotheses for remediation."""

    evidence: EvidenceAgentOutput

    diagnosis: DiagnosisAgentOutput

    historical_knowledge: list[KnowledgeReference] = Field(
        default_factory=list
    )

    historical_memories: list[RemediationMemoryReference] = Field(
        default_factory=list,
        max_length=3,
    )

    @model_validator(mode="after")
    def validate_unique_memory_references(self):
        references = [
            memory.historical_reference
            for memory in self.historical_memories
        ]

        if len(references) != len(set(references)):
            raise ValueError(
                "Historical memory references must be unique."
            )

        return self
