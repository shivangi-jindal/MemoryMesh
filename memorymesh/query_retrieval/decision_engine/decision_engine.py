from datetime import datetime

from memorymesh.decision_engine.candidate_decider import CandidateDecider
from memorymesh.decision_engine.fact_validator import IncomingFactValidator
from memorymesh.decision_engine.schemas import (
    DecisionAction,
    DecisionResult,
    ProcessingStatus,
    SourceEvidence,
)
from memorymesh.decision_support.score_calculator import ScoreCalculator
from memorymesh.schemas.memory import FactCertainty


class DecisionEngine:
    """Produces Step 4 action proposals without writing to the database."""

    def __init__(self, score_calculator: ScoreCalculator | None = None):
        self.validator = IncomingFactValidator()
        self.candidate_decider = CandidateDecider(score_calculator or ScoreCalculator())

    @staticmethod
    def _source_evidence(source) -> SourceEvidence:
        return SourceEvidence(
            source_id=source.source_id,
            source_type=source.source_type,
            source_ref=source.source_ref,
            trust_score=source.trust_score,
            event_date=str(source.event_date),
            received_at=source.received_at,
        )

    def decide(self, incoming, source, retrieval_result, detection_result, *, as_of: datetime | None = None) -> DecisionResult:
        fact, fact_snapshot, validation_error = self.validator.validate(incoming)
        incoming_id = fact.memory_id if fact is not None else fact_snapshot.get("memory_id") if isinstance(fact_snapshot, dict) else None
        if validation_error:
            return DecisionResult(
                incoming_memory_id=incoming_id,
                incoming_source_id=source.source_id,
                incoming_source=self._source_evidence(source),
                incoming_fact=fact_snapshot if isinstance(fact_snapshot, dict) else {"raw": fact_snapshot},
                status=ProcessingStatus.REJECTED,
                action=DecisionAction.REJECT,
                reason=validation_error,
            )
        if fact.certainty == FactCertainty.UNCERTAIN:
            return DecisionResult(
                incoming_memory_id=fact.memory_id,
                incoming_source_id=source.source_id,
                incoming_source=self._source_evidence(source),
                incoming_fact=fact_snapshot,
                status=ProcessingStatus.REVIEW,
                action=DecisionAction.HOLD,
                reason="Uncertain information requires review and cannot enter confirmed-memory conflict resolution.",
            )
        if fact.source_id != source.source_id:
            return DecisionResult(
                incoming_memory_id=fact.memory_id,
                incoming_source_id=source.source_id,
                incoming_source=self._source_evidence(source),
                incoming_fact=fact_snapshot,
                status=ProcessingStatus.REJECTED,
                action=DecisionAction.REJECT,
                reason="Incoming fact source_id does not match the supplied source record.",
            )
        if detection_result.new_memory_id != fact.memory_id or detection_result.new_source_id != source.source_id:
            return DecisionResult(
                incoming_memory_id=fact.memory_id,
                incoming_source_id=source.source_id,
                incoming_source=self._source_evidence(source),
                incoming_fact=fact_snapshot,
                status=ProcessingStatus.REVIEW,
                action=DecisionAction.HOLD,
                reason="Step 3 result identity does not match the incoming fact and source.",
            )

        if not retrieval_result.candidates:
            return DecisionResult(
                incoming_memory_id=fact.memory_id,
                incoming_source_id=source.source_id,
                incoming_source=self._source_evidence(source),
                incoming_fact=fact_snapshot,
                status=ProcessingStatus.ACCEPTED,
                decisions=[],
                action=DecisionAction.ADD,
                reason="No existing candidates were retrieved; add the incoming fact.",
            )

        decisions = self.candidate_decider.decide(
            fact, source, retrieval_result, detection_result, as_of=as_of
        )
        status = (
            ProcessingStatus.REVIEW
            if any(item.status == ProcessingStatus.REVIEW for item in decisions)
            else ProcessingStatus.ACCEPTED
        )
        return DecisionResult(
            incoming_memory_id=fact.memory_id,
            incoming_source_id=source.source_id,
            incoming_source=self._source_evidence(source),
            incoming_fact=fact_snapshot,
            status=status,
            decisions=decisions,
            action=None,
            reason="Each retrieved candidate was evaluated independently; no persistence was performed.",
        )
