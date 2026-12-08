from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from memorymesh.decision_engine.schemas import DecisionAction, DecisionResult
from memorymesh.relationship_detection.schemas import Relationship
from memorymesh.retrieval.schemas import MemoryRecord


class ValidationStatus(StrEnum):
    CLEAR = "CLEAR"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    INCONSISTENT = "INCONSISTENT"


class FindingType(StrEnum):
    ACTIVE_CONTRADICTION = "ACTIVE_CONTRADICTION"
    CONFLICTING_ACTION_PLAN = "CONFLICTING_ACTION_PLAN"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    MISSING_REFERENCE = "MISSING_REFERENCE"
    MISSING_DECISION = "MISSING_DECISION"
    DUPLICATE_DECISION = "DUPLICATE_DECISION"
    INCOMPATIBLE_ACTION = "INCOMPATIBLE_ACTION"
    UNSUPPORTED_ACTION = "UNSUPPORTED_ACTION"


class ProposedMemoryKind(StrEnum):
    EXISTING = "EXISTING"
    INCOMING = "INCOMING"


class ProposedMemoryStatus(StrEnum):
    ACTIVE = "ACTIVE"
    REPLACED = "REPLACED"
    PROPOSED = "PROPOSED"
    PENDING_REVIEW = "PENDING_REVIEW"
    PROPOSED_AND_PENDING = "PROPOSED_AND_PENDING"


class ProposedMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: ProposedMemoryKind
    status: ProposedMemoryStatus
    memory_id: str
    existing_memory: MemoryRecord | None = None
    incoming_fact: dict | None = None
    actions: list[DecisionAction] = Field(default_factory=list)
    replacement_targets: list[str] = Field(default_factory=list)


class ValidationFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding_type: FindingType
    incoming_memory_id: str | None = None
    affected_memory_ids: list[str] = Field(default_factory=list)
    related_actions: list[DecisionAction] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    explanation: str


class ProposedActiveState(BaseModel):
    existing_memories: list[ProposedMemory] = Field(default_factory=list)
    incoming_memories: list[ProposedMemory] = Field(default_factory=list)


class ConsistencyValidationResult(BaseModel):
    status: ValidationStatus
    proposed_state: ProposedActiveState
    findings: list[ValidationFinding] = Field(default_factory=list)
    decision_result: DecisionResult
