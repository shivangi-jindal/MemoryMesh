from datetime import date, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from memorymesh.schemas.fact_certainty import FactCertainty
from memorymesh.schemas.relationship import RelationshipClaim, RelationshipReviewSnapshot


class ExtractedFact(BaseModel):
    """A single claim supported by one source sentence."""

    model_config = ConfigDict(extra="forbid")

    memory_id: str = Field(default_factory=lambda: f"M-{uuid4().hex[:12]}")
    text: str
    subject: str
    attribute: str
    value: str
    context: dict[str, str] = Field(default_factory=dict)
    valid_from: str | None = None
    valid_until: str | None = None
    certainty: FactCertainty = FactCertainty.CONFIRMED
    created_at: datetime | None = None
    expired_at: datetime | None = None
    source_id: str


class ReviewItem(BaseModel):
    """A sentence that should not be silently turned into a memory."""

    text: str
    reason: str
    source_id: str
    fact_snapshot: ExtractedFact | None = None
    relationship_snapshot: RelationshipClaim | None = None


class ReviewStatus(StrEnum):
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    DISMISSED = "DISMISSED"


class UnstructuredReviewSnapshot(BaseModel):
    """Original text and source when extraction could not form a Fact."""

    model_config = ConfigDict(extra="forbid")

    text: str
    source_id: str


class UncertainFactReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_id: str
    source_id: str
    fact: ExtractedFact | RelationshipReviewSnapshot | UnstructuredReviewSnapshot
    reason: str
    status: ReviewStatus
    source_type: str | None = None
    source_ref: str | None = None
    trust_score: float | None = Field(default=None, ge=0.0, le=1.0)
    event_date: date | None = None
    received_at: datetime | None = None


class ExtractedFactWithEmbedding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact: ExtractedFact
    embedding: list[float] | None = None


class ExtractionResult(BaseModel):
    facts: list[ExtractedFactWithEmbedding] = Field(default_factory=list)
    review_items: list[ReviewItem] = Field(default_factory=list)
    relationships: list[RelationshipClaim] = Field(default_factory=list)
