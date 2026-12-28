
from datetime import datetime, timezone
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


MAX_INCIDENT_ID = 9223372036854775807


class MemorySchema(BaseModel):
    """Base schema for validated memory records."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
    )


class VerifiedMemoryInput(MemorySchema):
    """Human-verified incident outcome eligible for memory storage."""

    incident_id: int = Field(
        ge=1,
        le=MAX_INCIDENT_ID,
    )

    service_name: str = Field(
        min_length=1,
        max_length=200,
    )

    symptom_summary: str = Field(
        min_length=1,
        max_length=2000,
    )

    verified_root_cause: str = Field(
        min_length=1,
        max_length=2000,
    )

    verified_resolution: str = Field(
        min_length=1,
        max_length=3000,
    )

    verification_evidence: str = Field(
        min_length=1,
        max_length=3000,
    )

    verified_by: str = Field(
        min_length=1,
        max_length=200,
    )

    verified_at: datetime

    @field_validator("verified_at")
    @classmethod
    def validate_verified_at(
        cls,
        value: datetime,
    ) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "Verification timestamp must be timezone-aware"
            )

        value = value.astimezone(timezone.utc)

        if value > datetime.now(timezone.utc):
            raise ValueError(
                "Verification timestamp cannot be in the future"
            )

        return value


class EpisodicMemory(VerifiedMemoryInput):
    """Persistent verified incident memory record."""

    memory_id: int = Field(
        ge=1,
        le=MAX_INCIDENT_ID,
    )

    created_at: datetime

    expires_at: datetime

    status: Literal[
        "active",
        "revoked",
        "expired",
    ] = "active"

    @field_validator("created_at", "expires_at")
    @classmethod
    def validate_timestamp(
        cls,
        value: datetime,
    ) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "Memory timestamps must be timezone-aware"
            )

        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_memory_lifecycle(self) -> Self:
        if self.created_at < self.verified_at:
            raise ValueError(
                "Memory cannot be created before verification"
            )

        if self.created_at > datetime.now(timezone.utc):
            raise ValueError(
                "Memory creation timestamp cannot be in the future"
            )

        if self.expires_at <= self.created_at:
            raise ValueError(
                "Memory expiration must be after creation"
            )

        return self
