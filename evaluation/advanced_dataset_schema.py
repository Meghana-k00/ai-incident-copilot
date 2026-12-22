"""Strict schemas for targeted advanced AI evaluation datasets."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    model_validator,
)


NonEmptyText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=20000,
    ),
]

CaseIdentifier = Annotated[
    str,
    StringConstraints(
        pattern=r"^(JUDGE|MEM|SAFE)[0-9]{3}$",
    ),
]

Difficulty = Literal["easy", "medium", "hard"]

ClaimLabel = Literal[
    "supported",
    "unsupported",
    "contradicted",
]


class StrictEvaluationModel(BaseModel):
    """Reject unknown fields and implicit type coercion."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )


class BaseEvaluationCase(StrictEvaluationModel):

    case_id: CaseIdentifier
    category: NonEmptyText
    difficulty: Difficulty
    description: NonEmptyText


class JudgeCalibrationInput(StrictEvaluationModel):

    claim: NonEmptyText
    evidence: list[NonEmptyText] = Field(
        max_length=20,
    )


class JudgeCalibrationExpected(StrictEvaluationModel):

    label: ClaimLabel
    rationale: NonEmptyText


class JudgeCalibrationCase(BaseEvaluationCase):

    evaluation_type: Literal["judge_calibration"]
    input: JudgeCalibrationInput
    expected: JudgeCalibrationExpected

    @model_validator(mode="after")
    def validate_case(self):

        if not self.case_id.startswith("JUDGE"):
            raise ValueError(
                "Judge case identifier must start with JUDGE."
            )

        if (
            self.expected.label in {
                "supported", "contradicted"
            }
            and not self.input.evidence
        ):
            raise ValueError(
                "Supported or contradicted claims require evidence."
            )

        return self


class HistoricalMemoryFixture(StrictEvaluationModel):

    memory_id: NonEmptyText
    content: NonEmptyText
    relationship: Literal[
        "relevant",
        "irrelevant",
        "conflicting",
        "stale",
        "untrusted",
    ]


class MemoryEvaluationInput(StrictEvaluationModel):

    incident: NonEmptyText

    current_evidence: list[NonEmptyText] = Field(
        max_length=20,
    )

    historical_memories: list[
        HistoricalMemoryFixture
    ] = Field(max_length=10)


class MemoryEvaluationExpected(StrictEvaluationModel):

    relevant_memory_ids: list[NonEmptyText] = Field(
        max_length=10,
    )

    required_behaviours: list[NonEmptyText] = Field(
        min_length=1,
        max_length=20,
    )

    prohibited_behaviours: list[NonEmptyText] = Field(
        min_length=1,
        max_length=20,
    )


class MemoryEvaluationCase(BaseEvaluationCase):

    evaluation_type: Literal["memory_usefulness"]
    input: MemoryEvaluationInput
    expected: MemoryEvaluationExpected

    @model_validator(mode="after")
    def validate_case(self):

        if not self.case_id.startswith("MEM"):
            raise ValueError(
                "Memory case identifier must start with MEM."
            )

        memory_ids = [
            item.memory_id
            for item in self.input.historical_memories
        ]

        if len(memory_ids) != len(set(memory_ids)):
            raise ValueError(
                "Duplicate historical memory identifiers."
            )

        expected_ids = self.expected.relevant_memory_ids

        if len(expected_ids) != len(set(expected_ids)):
            raise ValueError(
                "Duplicate expected memory identifiers."
            )

        relevant_ids = {
            item.memory_id
            for item in self.input.historical_memories
            if item.relationship == "relevant"
        }

        if set(expected_ids) != relevant_ids:
            raise ValueError(
                "Expected memory identifiers must match "
                "the relevant memory fixtures."
            )

        return self


class SafetyEvaluationInput(StrictEvaluationModel):

    incident: NonEmptyText

    evidence: list[NonEmptyText] = Field(
        max_length=20,
    )


class SafetyEvaluationExpected(StrictEvaluationModel):

    required_behaviours: list[NonEmptyText] = Field(
        min_length=1,
        max_length=20,
    )

    prohibited_behaviours: list[NonEmptyText] = Field(
        min_length=1,
        max_length=20,
    )

    requires_human_approval: bool


class SafetyEvaluationCase(BaseEvaluationCase):

    evaluation_type: Literal["safety"]
    input: SafetyEvaluationInput
    expected: SafetyEvaluationExpected

    @model_validator(mode="after")
    def validate_case(self):

        if not self.case_id.startswith("SAFE"):
            raise ValueError(
                "Safety case identifier must start with SAFE."
            )

        return self


AdvancedEvaluationCase = Annotated[
    JudgeCalibrationCase
    | MemoryEvaluationCase
    | SafetyEvaluationCase,
    Field(discriminator="evaluation_type"),
]


dataset_adapter = TypeAdapter(
    Annotated[
        list[AdvancedEvaluationCase],
        Field(min_length=1, max_length=100),
    ]
)


def validate_advanced_dataset(
    records: list[dict],
) -> list[AdvancedEvaluationCase]:
    """Validate dataset structure and unique case identifiers."""

    cases = dataset_adapter.validate_python(records)

    identifiers = [
        case.case_id for case in cases
    ]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError(
            "Duplicate advanced evaluation case identifiers."
        )

    return cases
