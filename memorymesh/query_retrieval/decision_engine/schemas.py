from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from memorymesh.decision_support.score_calculator import ScoreStatus
from memorymesh.relationship_detection.schemas import Relationship


class DecisionAction(StrEnum):
    ADD = "ADD"
    RETAIN = "RETAIN"
    HOLD = "HOLD"
    REPLACE = "REPLACE"
    REJECT = "REJECT"


class ProcessingStatus(StrEnum):
    ACCEPTED = "ACCEPTED"
    REVIEW = "REVIEW"
    REJECTED = "REJECTED"


class SourceEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    source_type: str
    source_ref: str | None = None
    trust_score: float | None = Field(default=None, ge=0.0, le=1.0)
    event_date: str | None = None
    received_at: datetime | None = None


class ScoreDetails(BaseModel):
    score: float | None
    status: ScoreStatus
    source_trust: float | None
    attribute: str | None = None
    decay_mode: str | None = None
    half_life_days: float | None = None
    age_days: float | None = None
    timestamp_used: datetime | None = None
    timestamp_field: str | None = None


class TimestampComparison(BaseModel):
    incoming_timestamp: datetime | None = None
    existing_timestamp: datetime | None = None
    incoming_is_newer: bool | None = None
    incoming_timestamp_field: str | None = None
    existing_timestamp_field: str | None = None


class CandidateDecision(BaseModel):
    existing_memory_id: str
    existing_source_id: str
    existing_source: SourceEvidence
    relationship: Relationship
    action: DecisionAction
    target_memory_id: str | None = None
    source_to_attach: SourceEvidence | None = None
    incoming_score: ScoreDetails | None = None
    existing_score: ScoreDetails | None = None
    timestamp_comparison: TimestampComparison | None = None
    status: ProcessingStatus
    reason: str


class DecisionResult(BaseModel):
    incoming_memory_id: str | None
    incoming_source_id: str
    incoming_source: SourceEvidence
    incoming_fact: dict[str, Any]
    status: ProcessingStatus
    decisions: list[CandidateDecision] = Field(default_factory=list)
    action: DecisionAction | None = None
    reason: str
