from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from memorymesh.schemas.memory import FactCertainty
from memorymesh.schemas.source import SourceRecord


class MemoryRecord(BaseModel):
    """A stored memory returned by the database retrievers."""

    model_config = ConfigDict(extra="forbid")

    memory_id: str
    text: str
    subject: str
    attribute: str
    value: str
    context: dict[str, str] = Field(default_factory=dict)
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    created_at: datetime | None = None
    expired_at: datetime | None = None
    recorded_at: datetime | None = None
    source_id: str
    source_type: str
    source_ref: str | None = None
    trust_score: float | None = Field(default=None, ge=0.0, le=1.0)
    event_date: date
    received_at: datetime
    supporting_sources: list[SourceRecord] = Field(default_factory=list)


class IncomingFact(BaseModel):
    """The Step 1 query fields consumed by candidate retrieval."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    attribute: str
    valid_from: datetime | None = None
    context: dict[str, str] = Field(default_factory=dict)
    embedding: list[float] | None = None

    @field_validator("valid_from")
    @classmethod
    def require_timezone_aware_reference_time(cls, value):
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("Incoming valid_from must be timezone-aware")
        return value

    @property
    def reference_time(self) -> datetime:
        if self.valid_from is None:
            raise ValueError("Incoming fact valid_from is required for temporal retrieval")
        return self.valid_from

    @classmethod
    def from_extracted(cls, extracted):
        if extracted.fact.certainty != FactCertainty.CONFIRMED:
            raise ValueError("Uncertain facts are excluded from confirmed-memory retrieval")
        return cls(
            subject=extracted.fact.subject,
            attribute=extracted.fact.attribute,
            valid_from=extracted.fact.valid_from,
            context=extracted.fact.context,
            embedding=extracted.embedding,
        )


class SearchHit(BaseModel):
    memory: MemoryRecord
    cosine_distance: float | None = None


class RankedCandidate(BaseModel):
    memory: MemoryRecord
    matched_by: list[Literal["entity", "attribute", "semantic"]]
    semantic_similarity: float
    context_match: Literal["match", "unknown", "mismatch"]
    relevance_score: float = Field(ge=0.0, le=1.0)


class RetrievalResult(BaseModel):
    candidates: list[RankedCandidate] = Field(default_factory=list)
    top_k: int = Field(gt=0)
    total_unique_candidates: int = Field(ge=0)
