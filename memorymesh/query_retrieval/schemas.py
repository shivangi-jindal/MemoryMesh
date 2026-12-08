from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from memorymesh.retrieval.schemas import MemoryRecord


class QueryIntent(StrEnum):
    CURRENT = "CURRENT"
    HISTORICAL = "HISTORICAL"
    HISTORY = "HISTORY"


class LLMQueryUnderstanding(BaseModel):
    """Provider response contract; unknown retrieval criteria remain null."""

    model_config = ConfigDict(extra="forbid", strict=True)

    entity: str | None
    attribute: str | None
    context: dict[str, str] | None
    reference_time: str | None
    intent: QueryIntent


class RetrievalQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_question: str
    semantic_query: str
    entity: str | None = None
    attribute: str | None = None
    context: dict[str, str] | None = None
    reference_time: datetime
    intent: QueryIntent

    @field_validator("reference_time")
    @classmethod
    def require_aware_reference_time(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("reference_time must be timezone-aware")
        return value



class QueryCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory: MemoryRecord
    matched_by: list[str]
    semantic_similarity: float | None = Field(default=None, ge=0.0, le=1.0)


class QueryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: RetrievalQuery
    candidates: list[QueryCandidate] = Field(default_factory=list)
    answer: str
    clarification_required: bool = False
    clarification: str | None = None
