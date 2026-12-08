from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Relationship(StrEnum):
    CONTRADICTION = "CONTRADICTION"
    CONSISTENT = "CONSISTENT"
    RELATED = "RELATED"
    UNRELATED = "UNRELATED"
    UNCERTAIN = "UNCERTAIN"


class CheckResult(StrEnum):
    MATCH = "MATCH"
    DIFFERENT = "DIFFERENT"
    UNKNOWN = "UNKNOWN"
    EQUAL = "EQUAL"
    COMPATIBLE = "COMPATIBLE"
    INCOMPATIBLE = "INCOMPATIBLE"
    OVERLAP = "OVERLAP"
    NON_OVERLAP = "NON_OVERLAP"


class ComparisonChecks(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity: CheckResult
    attribute: CheckResult
    context: CheckResult
    value: CheckResult
    temporal: CheckResult


class MemoryIdentity(BaseModel):
    memory_id: str
    source_id: str


class FactIdentity(BaseModel):
    memory_id: str
    source_id: str


class ExistingSourceProvenance(BaseModel):
    source_type: str
    source_ref: str | None = None
    trust_score: float | None = Field(default=None, ge=0.0, le=1.0)
    event_date: str
    received_at: str


class Comparison(BaseModel):
    existing_memory_id: str
    existing_source_id: str
    existing_source: ExistingSourceProvenance
    relationship: Relationship
    checks: ComparisonChecks
    reason: str


class DetectionResult(BaseModel):
    new_memory_id: str
    new_source_id: str
    comparisons: list[Comparison] = Field(default_factory=list)
