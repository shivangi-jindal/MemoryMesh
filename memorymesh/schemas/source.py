from datetime import datetime, timezone
from typing import Any, ClassVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from memorymesh.schemas.source_trust_policy import DEFAULT_SOURCE_TRUST_POLICY, SourceTrustPolicy


class SourceRecord(BaseModel):
    """Source provenance, source reliability, and separate event/intake times."""

    model_config = ConfigDict(extra="forbid")

    _trust_policy: ClassVar[SourceTrustPolicy] = DEFAULT_SOURCE_TRUST_POLICY

    source_id: str = Field(default_factory=lambda: f"S-{uuid4().hex[:12]}")
    source_type: str = "unknown"
    source_ref: str | None = None
    trust_score: float | None = Field(default=None, ge=0.0, le=1.0)
    event_date: str
    received_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="before")
    @classmethod
    def assign_default_source_trust(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        values = dict(values)
        received_at = values.get("received_at")
        if "received_at" not in values:
            received_at = datetime.now(timezone.utc)
        elif received_at is None:
            return values
        elif isinstance(received_at, str):
            try:
                received_at = datetime.fromisoformat(received_at.replace("Z", "+00:00"))
            except ValueError:
                received_at = None
        if isinstance(received_at, datetime):
            received_at = (
                received_at.replace(tzinfo=timezone.utc)
                if received_at.tzinfo is None
                else received_at.astimezone(timezone.utc)
            )
            values["received_at"] = received_at
            values.setdefault("event_date", received_at.date().isoformat())
        if "trust_score" not in values:
            source_type = values.get("source_type", "unknown")
            values["trust_score"] = cls._trust_policy.score_for(source_type)
        return values

    @classmethod
    def configure_trust_policy(cls, policy: SourceTrustPolicy) -> None:
        """Replace the centralized defaults for subsequently created records."""
        cls._trust_policy = policy
