from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from memorymesh.consistency_validation.schemas import ConsistencyValidationResult
from memorymesh.decision_engine.schemas import SourceEvidence
from memorymesh.schemas.memory import ExtractedFactWithEmbedding
from memorymesh.schemas.source import SourceRecord


class PlanEligibility(StrEnum):
    """Whether planning allows an operation to be executed."""

    ELIGIBLE = "ELIGIBLE"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    BLOCKED = "BLOCKED"


class PlannedOperationType(StrEnum):
    """Atomic persistence operations supported by the Step 6 repository."""

    STORE_ACCEPTED = "STORE_ACCEPTED"
    ATTACH_SOURCE = "ATTACH_SOURCE"


class OperationExecutionStatus(StrEnum):
    """Outcome of one planned operation after execution is attempted."""

    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


class ExecutionStatus(StrEnum):
    """Aggregate result of executing a plan."""

    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    NOT_STARTED = "NOT_STARTED"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class PlannedMemoryOperation(BaseModel):
    """One accepted fact to store, optionally closing replaced memories."""

    model_config = ConfigDict(extra="forbid")

    memory_id: str
    operation: PlannedOperationType = PlannedOperationType.STORE_ACCEPTED
    eligibility: PlanEligibility
    source_record: SourceRecord
    accepted_fact: ExtractedFactWithEmbedding
    supersedes: list[str] = Field(default_factory=list)
    reason: str

    @model_validator(mode="after")
    def validate_storage_references(self):
        fact = self.accepted_fact.fact
        if self.memory_id != fact.memory_id:
            raise ValueError("memory_id must match accepted_fact.fact.memory_id")
        if self.source_record.source_id != fact.source_id:
            raise ValueError("source_record.source_id must match accepted_fact.fact.source_id")
        if self.operation == PlannedOperationType.STORE_ACCEPTED:
            if not self.accepted_fact.embedding:
                raise ValueError("STORE_ACCEPTED requires an embedding vector")
        return self


class PlannedSourceAttachment(BaseModel):
    """Attach source provenance to an existing canonical memory on RETAIN."""

    model_config = ConfigDict(extra="forbid")

    memory_id: str
    eligibility: PlanEligibility
    source_record: SourceRecord
    source_evidence: SourceEvidence
    reason: str

    @model_validator(mode="after")
    def validate_source_identity(self):
        source = self.source_record
        evidence = self.source_evidence
        if evidence.source_id != source.source_id:
            raise ValueError("source_evidence.source_id must match source_record.source_id")
        if evidence.source_type != source.source_type:
            raise ValueError("source_evidence.source_type must match source_record.source_type")
        if evidence.source_ref != source.source_ref:
            raise ValueError("source_evidence.source_ref must match source_record.source_ref")
        if evidence.trust_score != source.trust_score:
            raise ValueError("source_evidence.trust_score must match source_record.trust_score")
        if evidence.event_date != source.event_date:
            raise ValueError("source_evidence.event_date must match source_record.event_date")
        if evidence.received_at != source.received_at:
            raise ValueError("source_evidence.received_at must match source_record.received_at")
        return self


class ExecutionPlan(BaseModel):
    """Step 6's eligible operations and the Step 5 validation they follow."""

    model_config = ConfigDict(extra="forbid")

    eligibility: PlanEligibility
    validation_result: ConsistencyValidationResult
    operations: list[PlannedMemoryOperation] = Field(default_factory=list)
    source_attachments: list[PlannedSourceAttachment] = Field(default_factory=list)


class MemoryExecutionOutcome(BaseModel):
    """Actual result for one memory operation, distinct from its eligibility."""

    model_config = ConfigDict(extra="forbid")

    memory_id: str
    operation: PlannedOperationType
    status: OperationExecutionStatus
    error: str | None = None
    review_id: str | None = None


class ExecutionResult(BaseModel):
    """Aggregate execution status and per-memory outcomes for a plan."""

    model_config = ConfigDict(extra="forbid")

    status: ExecutionStatus
    plan: ExecutionPlan
    outcomes: list[MemoryExecutionOutcome] = Field(default_factory=list)
    review_id: str | None = None
    review_error: str | None = None
