from dataclasses import asdict

from memorymesh.decision_engine.schemas import (
    CandidateDecision,
    DecisionAction,
    ProcessingStatus,
    ScoreDetails,
    SourceEvidence,
)
from memorymesh.decision_engine.timestamp_comparator import TimestampComparator
from memorymesh.relationship_detection.schemas import Relationship


class CandidateDecider:
    """Evaluates each retrieved candidate independently."""

    def __init__(self, score_calculator, timestamp_comparator: TimestampComparator | None = None):
        self.score_calculator = score_calculator
        self.timestamp_comparator = timestamp_comparator or TimestampComparator()

    @staticmethod
    def _score_details(result) -> ScoreDetails:
        return ScoreDetails(**asdict(result))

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

    def decide(self, fact, source, retrieval_result, detection_result, *, as_of=None) -> list[CandidateDecision]:
        if not retrieval_result.candidates:
            return []
        comparisons = {
            (item.existing_memory_id, item.existing_source_id): item
            for item in detection_result.comparisons
        }
        decisions = []
        incoming_score = self.score_calculator.calculate_new(source)
        for candidate in retrieval_result.candidates:
            memory = candidate.memory
            comparison = comparisons.get((memory.memory_id, memory.source_id))
            if comparison is None:
                decisions.append(CandidateDecision(
                    existing_memory_id=memory.memory_id,
                    existing_source_id=memory.source_id,
                    existing_source=SourceEvidence(
                        source_id=memory.source_id, source_type=memory.source_type,
                        source_ref=memory.source_ref, trust_score=memory.trust_score,
                        event_date=memory.event_date.isoformat(), received_at=memory.received_at,
                    ),
                    relationship=Relationship.UNCERTAIN,
                    action=DecisionAction.HOLD,
                    status=ProcessingStatus.REVIEW,
                    reason="No matching Step 3 comparison was supplied for this retrieved candidate.",
                ))
                continue

            common = {
                "existing_memory_id": memory.memory_id,
                "existing_source_id": memory.source_id,
                "existing_source": SourceEvidence(
                    source_id=memory.source_id,
                    source_type=memory.source_type,
                    source_ref=memory.source_ref,
                    trust_score=memory.trust_score,
                    event_date=memory.event_date.isoformat(),
                    received_at=memory.received_at,
                ),
                "relationship": comparison.relationship,
            }
            if comparison.relationship == Relationship.CONSISTENT:
                decisions.append(CandidateDecision(
                    **common,
                    action=DecisionAction.RETAIN,
                    target_memory_id=memory.memory_id,
                    source_to_attach=self._source_evidence(source),
                    status=ProcessingStatus.ACCEPTED,
                    reason="The incoming fact is consistent; retain the canonical memory and attach this source as separate evidence.",
                ))
            elif comparison.relationship in (Relationship.RELATED, Relationship.UNRELATED):
                decisions.append(CandidateDecision(
                    **common,
                    action=DecisionAction.ADD,
                    status=ProcessingStatus.ACCEPTED,
                    reason=f"The relationship is {comparison.relationship.value}; store the incoming fact as a separate memory.",
                ))
            elif comparison.relationship == Relationship.UNCERTAIN:
                decisions.append(CandidateDecision(
                    **common,
                    action=DecisionAction.HOLD,
                    status=ProcessingStatus.REVIEW,
                    reason="Relationship evidence is uncertain; hold the incoming fact for review.",
                ))
            else:
                decisions.append(self._decide_contradiction(
                    common, fact, source, memory, incoming_score, as_of
                ))

        # Candidate actions describe proposals for one incoming fact. If one
        # candidate already establishes that fact as canonical, an unrelated
        # candidate must not independently propose inserting the same fact.
        # Keep a decision for every candidate; the suppressed RETAIN is a
        # validation-visible no-op and is not a source attachment.
        has_canonical_match = any(
            item.relationship == Relationship.CONSISTENT
            and item.action == DecisionAction.RETAIN
            for item in decisions
        )
        if has_canonical_match:
            decisions = [
                item.model_copy(update={
                    "action": DecisionAction.RETAIN,
                    "target_memory_id": None,
                    "source_to_attach": None,
                    "reason": (
                        "The incoming fact is already represented by a consistent canonical memory; "
                        "do not add a duplicate because this candidate is unrelated."
                    ),
                })
                if item.relationship == Relationship.UNRELATED
                and item.action == DecisionAction.ADD
                else item
                for item in decisions
            ]
        return decisions

    def _decide_contradiction(self, common, fact, source, memory, incoming_score, as_of):
        new_details = self._score_details(incoming_score)
        try:
            old_score = self.score_calculator.calculate_old(memory, as_of=as_of)
            old_details = self._score_details(old_score)
            time_comparison = self.timestamp_comparator.compare(fact, source, memory)
        except (ValueError, TypeError, OverflowError) as exc:
            return CandidateDecision(
                **common,
                action=DecisionAction.HOLD,
                incoming_score=new_details,
                status=ProcessingStatus.REVIEW,
                reason=f"Cannot safely evaluate contradiction scores or timestamps: {exc}",
            )

        can_compare_scores = (
            incoming_score.score is not None
            and incoming_score.status.value == "available"
            and old_score.score is not None
            and old_score.status.value == "available"
        )
        if can_compare_scores and time_comparison.incoming_is_newer is True and incoming_score.score > old_score.score:
            return CandidateDecision(
                **common,
                action=DecisionAction.REPLACE,
                target_memory_id=memory.memory_id,
                incoming_score=new_details,
                existing_score=old_details,
                timestamp_comparison=time_comparison,
                status=ProcessingStatus.ACCEPTED,
                reason="The incoming fact is newer and its source-trust score is strictly greater than the existing decayed score.",
            )

        return CandidateDecision(
            **common,
            action=DecisionAction.HOLD,
            incoming_score=new_details,
            existing_score=old_details,
            timestamp_comparison=time_comparison,
            status=ProcessingStatus.REVIEW,
            reason=self._hold_reason(incoming_score, old_score, time_comparison),
        )

    @staticmethod
    def _hold_reason(incoming_score, old_score, timestamps) -> str:
        if incoming_score.score is None or old_score.score is None:
            return (
                "Required score is unavailable; hold for review. "
                f"Incoming score status: {incoming_score.status.value}; "
                f"existing score status: {old_score.status.value}."
            )
        if timestamps.incoming_is_newer is None:
            return "A required timestamp is unavailable; hold for review."
        if not timestamps.incoming_is_newer:
            return "The incoming fact is not newer than the existing memory; hold for review."
        if incoming_score.score <= old_score.score:
            return "The incoming score is not strictly greater than the existing decayed score; hold for review."
        return "Contradiction did not meet replacement requirements; hold for review."
