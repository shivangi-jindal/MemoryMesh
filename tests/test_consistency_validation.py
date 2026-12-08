from datetime import date, datetime, timezone

import pytest

from memorymesh.consistency_validation import ConsistencyValidationPipeline, ValidationStatus
from memorymesh.consistency_validation.schemas import (
    FindingType,
    ProposedMemoryStatus,
)
from memorymesh.decision_engine.schemas import (
    CandidateDecision,
    DecisionAction,
    DecisionResult,
    ProcessingStatus,
    ScoreDetails,
    SourceEvidence,
    TimestampComparison,
)
from memorymesh.execution.execution_pipeline import ExecutionPipeline
from memorymesh.execution.memory_writer import MemoryWriter
from memorymesh.execution.schemas import ExecutionStatus
from memorymesh.relationship_detection.schemas import Relationship
from memorymesh.retrieval.schemas import MemoryRecord, RankedCandidate, RetrievalResult
from memorymesh.schemas.memory import ExtractedFact, ExtractedFactWithEmbedding
from memorymesh.schemas.source import SourceRecord


def memory(memory_id, *, source_id=None, value="3.10", context=None, attribute="python_version"):
    source_id = source_id or f"S_{memory_id}"
    return MemoryRecord(
        memory_id=memory_id,
        text=f"Server A runs Python {value}",
        subject="Server A",
        attribute=attribute,
        value=value,
        context=context or {"environment": "production"},
        valid_from=datetime(2026, 1, 1, tzinfo=timezone.utc),
        valid_until=None,
        recorded_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        source_id=source_id,
        source_type="direct_user",
        source_ref=f"memory/{memory_id}",
        trust_score=0.95,
        event_date=date(2026, 1, 1),
        received_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def ranked(item):
    return RankedCandidate(
        memory=item,
        matched_by=["entity", "attribute"],
        semantic_similarity=0.9,
        context_match="match",
        relevance_score=0.9,
    )


def decision(item, action, relationship=Relationship.RELATED, *, target=None):
    if action == DecisionAction.RETAIN and target is None:
        target = item.memory_id
    evidence = {}
    if relationship == Relationship.CONTRADICTION and action == DecisionAction.REPLACE:
        evidence = {
            "incoming_score": ScoreDetails(score=0.95, status="available", source_trust=0.95),
            "existing_score": ScoreDetails(score=0.5, status="available", source_trust=0.95),
            "timestamp_comparison": TimestampComparison(
                incoming_timestamp=datetime(2026, 12, 5, tzinfo=timezone.utc),
                existing_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                incoming_is_newer=True,
                incoming_timestamp_field="valid_from",
                existing_timestamp_field="valid_from",
            ),
        }
    return CandidateDecision(
        existing_memory_id=item.memory_id,
        existing_source_id=item.source_id,
        existing_source=SourceEvidence(
            source_id=item.source_id,
            source_type=item.source_type,
            source_ref=item.source_ref,
            trust_score=item.trust_score,
            event_date=item.event_date.isoformat(),
            received_at=item.received_at,
        ),
        relationship=relationship,
        action=action,
        target_memory_id=target,
        source_to_attach=None,
        status=ProcessingStatus.REVIEW if action == DecisionAction.HOLD else ProcessingStatus.ACCEPTED,
        reason="fixture",
        **evidence,
    )


def result(decisions=(), *, incoming_id="M_NEW", action=None):
    return DecisionResult(
        incoming_memory_id=incoming_id,
        incoming_source_id="S_NEW",
        incoming_source=SourceEvidence(
            source_id="S_NEW", source_type="direct_user", source_ref="chat/1",
            trust_score=0.95, event_date="2026-12-05",
            received_at=datetime(2026, 12, 5, tzinfo=timezone.utc),
        ),
        incoming_fact={
            "memory_id": incoming_id,
            "source_id": "S_NEW",
            "text": "Server A now runs Python 3.12 in production.",
            "subject": "Server A",
            "attribute": "python_version",
            "value": "3.12",
            "context": {"environment": "production"},
            "valid_from": "2026-12-05T00:00:00+00:00",
            "valid_until": None,
            "certainty": "CONFIRMED",
            "created_at": None,
            "expired_at": None,
        },
        status=ProcessingStatus.REVIEW if any(d.action == DecisionAction.HOLD for d in decisions) else ProcessingStatus.ACCEPTED,
        decisions=list(decisions),
        action=action,
        reason="fixture result",
    )


def retrieval(*memories):
    return RetrievalResult(
        candidates=[ranked(item) for item in memories],
        top_k=1,
        total_unique_candidates=len(memories),
    )


def test_no_candidates_and_single_add_is_clear():
    output = ConsistencyValidationPipeline().validate(
        result(action=DecisionAction.ADD), retrieval()
    )
    assert output.status == ValidationStatus.CLEAR
    assert len(output.proposed_state.incoming_memories) == 1
    assert output.proposed_state.incoming_memories[0].status == ProposedMemoryStatus.PROPOSED


def test_top_level_add_without_accepted_step4_status_requires_review():
    step4 = result(action=DecisionAction.ADD).model_copy(
        update={"status": ProcessingStatus.REVIEW}
    )

    output = ConsistencyValidationPipeline().validate(step4, retrieval())

    assert output.status == ValidationStatus.NEEDS_REVIEW
    assert any(f.finding_type == FindingType.INCOMPATIBLE_ACTION for f in output.findings)


def test_multiple_add_decisions_for_same_fact_create_one_incoming_proposal():
    m1, m2 = memory("M1"), memory("M2", source_id="S2", value="3.11")
    step4 = result([decision(m1, DecisionAction.ADD), decision(m2, DecisionAction.ADD)])
    output = ConsistencyValidationPipeline().validate(step4, retrieval(m1, m2))
    assert output.status == ValidationStatus.CLEAR
    assert len(output.proposed_state.incoming_memories) == 1
    assert output.proposed_state.incoming_memories[0].actions == [DecisionAction.ADD]


def test_every_retrieved_candidate_requires_a_step4_decision():
    first, omitted = memory("M1"), memory("M2", source_id="S2", value="3.11")
    output = ConsistencyValidationPipeline().validate(
        result([decision(first, DecisionAction.ADD)]), retrieval(first, omitted)
    )

    assert output.status == ValidationStatus.NEEDS_REVIEW
    finding = next(f for f in output.findings if f.finding_type == FindingType.MISSING_DECISION)
    assert finding.affected_memory_ids == ["M2"]


def test_duplicate_step4_decisions_for_candidate_require_review():
    old = memory("M1")
    duplicate = decision(old, DecisionAction.ADD)
    output = ConsistencyValidationPipeline().validate(
        result([duplicate, duplicate.model_copy(deep=True)]), retrieval(old)
    )

    assert output.status == ValidationStatus.NEEDS_REVIEW
    finding = next(f for f in output.findings if f.finding_type == FindingType.DUPLICATE_DECISION)
    assert finding.affected_memory_ids == ["M1"]
    assert output.proposed_state.incoming_memories == []


def test_failed_step5_completeness_validation_prevents_execution():
    first, omitted = memory("M1"), memory("M2", source_id="S2", value="3.11")
    step4 = result([decision(first, DecisionAction.ADD)])
    step5 = ConsistencyValidationPipeline().validate(step4, retrieval(first, omitted))

    class RepositoryStub:
        def __init__(self):
            self.calls = []
            self.review_calls = []

        def store_accepted(self, *args, **kwargs):
            self.calls.append((args, kwargs))

        def store_for_review(self, source_record, review_item):
            self.review_calls.append((source_record, review_item))
            return review_item.fact_snapshot.memory_id

    source = SourceRecord(
        source_id="S_NEW", source_type="direct_user", event_date="2026-12-05",
        received_at=datetime(2026, 12, 5, tzinfo=timezone.utc),
    )
    fact = ExtractedFactWithEmbedding(
        fact=ExtractedFact(
            memory_id="M_NEW", source_id="S_NEW",
            text="Server A now runs Python 3.12 in production.",
            subject="Server A", attribute="python_version", value="3.12",
            context={"environment": "production"},
            valid_from="2026-12-05T00:00:00+00:00",
        ),
        embedding=[0.1, 0.2, 0.3],
    )
    repository = RepositoryStub()

    execution = ExecutionPipeline(MemoryWriter(repository)).execute(step4, step5, fact, source)

    assert step5.status == ValidationStatus.NEEDS_REVIEW
    assert execution.status == ExecutionStatus.NEEDS_REVIEW
    assert execution.plan.operations == []
    assert repository.calls == []
    assert execution.review_id == "M_NEW"
    assert len(repository.review_calls) == 1


@pytest.mark.parametrize(
    ("relationship", "action"),
    [
        (Relationship.CONSISTENT, DecisionAction.ADD),
        (Relationship.RELATED, DecisionAction.RETAIN),
        (Relationship.UNRELATED, DecisionAction.HOLD),
        (Relationship.UNCERTAIN, DecisionAction.ADD),
        (Relationship.CONTRADICTION, DecisionAction.ADD),
    ],
)
def test_relationship_and_action_mismatch_requires_review(relationship, action):
    old = memory("M1")
    output = ConsistencyValidationPipeline().validate(
        result([decision(old, action, relationship)]), retrieval(old)
    )

    assert output.status == ValidationStatus.NEEDS_REVIEW
    assert any(f.finding_type == FindingType.INCOMPATIBLE_ACTION for f in output.findings)
    if action == DecisionAction.HOLD:
        assert output.proposed_state.incoming_memories[0].status == ProposedMemoryStatus.PENDING_REVIEW
    else:
        assert output.proposed_state.incoming_memories == []


def test_contradiction_replace_requires_newer_timestamp_and_higher_available_score():
    old = memory("M1")
    invalid_replace = decision(
        old, DecisionAction.REPLACE, Relationship.CONTRADICTION, target="M1"
    ).model_copy(update={
        "incoming_score": ScoreDetails(score=0.4, status="available", source_trust=0.4),
        "existing_score": ScoreDetails(score=0.5, status="available", source_trust=0.5),
    })

    output = ConsistencyValidationPipeline().validate(result([invalid_replace]), retrieval(old))

    assert output.status == ValidationStatus.NEEDS_REVIEW
    assert any(f.finding_type == FindingType.INCOMPATIBLE_ACTION for f in output.findings)
    assert output.proposed_state.existing_memories[0].status == ProposedMemoryStatus.ACTIVE


def test_contradiction_cannot_hold_when_step4_replacement_criteria_are_met():
    old = memory("M1")
    invalid_hold = decision(old, DecisionAction.HOLD, Relationship.CONTRADICTION).model_copy(
        update={
            "incoming_score": ScoreDetails(score=0.95, status="available", source_trust=0.95),
            "existing_score": ScoreDetails(score=0.5, status="available", source_trust=0.5),
            "timestamp_comparison": TimestampComparison(
                incoming_timestamp=datetime(2026, 12, 5, tzinfo=timezone.utc),
                existing_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                incoming_is_newer=True,
            ),
        }
    )

    output = ConsistencyValidationPipeline().validate(result([invalid_hold]), retrieval(old))

    assert output.status == ValidationStatus.NEEDS_REVIEW
    assert any(f.finding_type == FindingType.INCOMPATIBLE_ACTION for f in output.findings)


def test_replace_excludes_target_and_proposes_incoming_fact():
    old = memory("M1")
    output = ConsistencyValidationPipeline().validate(
        result([decision(old, DecisionAction.REPLACE, Relationship.CONTRADICTION, target="M1")]),
        retrieval(old),
    )
    assert output.status == ValidationStatus.CLEAR
    assert output.proposed_state.existing_memories[0].status == ProposedMemoryStatus.REPLACED
    assert output.proposed_state.incoming_memories[0].replacement_targets == ["M1"]


def test_replace_plus_contradictory_hold_is_inconsistent_and_decisions_are_unchanged():
    replace_target, held = memory("M1"), memory("M2", source_id="S2", value="3.9")
    step4 = result([
        decision(replace_target, DecisionAction.REPLACE, Relationship.CONTRADICTION, target="M1"),
        decision(held, DecisionAction.HOLD, Relationship.CONTRADICTION),
    ])
    before = step4.model_dump(mode="json")
    output = ConsistencyValidationPipeline().validate(step4, retrieval(replace_target, held))
    assert output.status == ValidationStatus.INCONSISTENT
    assert any(f.finding_type == FindingType.ACTIVE_CONTRADICTION for f in output.findings)
    assert output.proposed_state.existing_memories[0].status == ProposedMemoryStatus.REPLACED
    assert output.proposed_state.existing_memories[1].status == ProposedMemoryStatus.ACTIVE
    assert [d.action for d in output.decision_result.decisions] == [DecisionAction.REPLACE, DecisionAction.HOLD]
    assert step4.model_dump(mode="json") == before


def test_all_known_contradictory_memories_replaced_has_no_false_conflict():
    first, second = memory("M1"), memory("M2", source_id="S2", value="3.9")
    step4 = result([
        decision(first, DecisionAction.REPLACE, Relationship.CONTRADICTION, target="M1"),
        decision(second, DecisionAction.REPLACE, Relationship.CONTRADICTION, target="M2"),
    ])
    output = ConsistencyValidationPipeline().validate(step4, retrieval(first, second))
    assert output.status == ValidationStatus.CLEAR
    assert all(item.status == ProposedMemoryStatus.REPLACED for item in output.proposed_state.existing_memories)
    assert not any(f.finding_type == FindingType.ACTIVE_CONTRADICTION for f in output.findings)


def test_related_memories_are_allowed_to_coexist():
    staging = memory("M1", context={"environment": "staging"})
    output = ConsistencyValidationPipeline().validate(
        result([decision(staging, DecisionAction.ADD, Relationship.RELATED)]),
        retrieval(staging),
    )
    assert output.status == ValidationStatus.CLEAR
    assert output.proposed_state.existing_memories[0].status == ProposedMemoryStatus.ACTIVE


def test_related_different_attribute_is_allowed_to_coexist():
    old = memory("M1", value="16 GB", attribute="memory")
    output = ConsistencyValidationPipeline().validate(
        result([decision(old, DecisionAction.ADD, Relationship.RELATED)]),
        retrieval(old),
    )
    assert output.status == ValidationStatus.CLEAR
    assert output.proposed_state.existing_memories[0].status == ProposedMemoryStatus.ACTIVE


def test_retain_and_add_for_same_incoming_fact_reports_conflicting_plan():
    canonical, related = memory("M1"), memory("M2", source_id="S2", value="3.11")
    output = ConsistencyValidationPipeline().validate(
        result([
            decision(canonical, DecisionAction.RETAIN, Relationship.CONSISTENT),
            decision(related, DecisionAction.ADD, Relationship.RELATED),
        ]),
        retrieval(canonical, related),
    )
    assert output.status == ValidationStatus.INCONSISTENT
    assert any(f.finding_type == FindingType.CONFLICTING_ACTION_PLAN for f in output.findings)


def test_suppressed_unrelated_retain_requires_a_valid_canonical_retain():
    unrelated = memory("M_UNRELATED", source_id="S_UNRELATED")
    suppressed = decision(unrelated, DecisionAction.RETAIN, Relationship.UNRELATED).model_copy(
        update={"target_memory_id": None, "source_to_attach": None}
    )

    output = ConsistencyValidationPipeline().validate(
        result([suppressed]), retrieval(unrelated)
    )

    assert output.status == ValidationStatus.NEEDS_REVIEW
    assert any(f.finding_type == FindingType.INCOMPATIBLE_ACTION for f in output.findings)


def test_hold_alone_needs_review_but_is_not_inconsistent():
    old = memory("M1")
    output = ConsistencyValidationPipeline().validate(
        result([decision(old, DecisionAction.HOLD, Relationship.UNCERTAIN)]),
        retrieval(old),
    )
    assert output.status == ValidationStatus.NEEDS_REVIEW
    assert any(f.finding_type == FindingType.REVIEW_REQUIRED for f in output.findings)
    assert not any(f.finding_type == FindingType.ACTIVE_CONTRADICTION for f in output.findings)
    assert output.proposed_state.incoming_memories[0].status == ProposedMemoryStatus.PENDING_REVIEW


def test_missing_retrieved_memory_reference_returns_finding():
    absent = memory("M_ABSENT")
    output = ConsistencyValidationPipeline().validate(
        result([decision(absent, DecisionAction.ADD)]), retrieval()
    )
    assert output.status == ValidationStatus.NEEDS_REVIEW
    finding = next(f for f in output.findings if f.finding_type == FindingType.MISSING_REFERENCE)
    assert finding.affected_memory_ids == ["M_ABSENT"]


def test_replace_with_missing_target_reference_needs_review():
    old = memory("M1")
    output = ConsistencyValidationPipeline().validate(
        result([decision(old, DecisionAction.REPLACE, Relationship.CONTRADICTION, target="M_MISSING")]),
        retrieval(old),
    )
    assert output.status == ValidationStatus.NEEDS_REVIEW
    assert any(f.finding_type == FindingType.MISSING_REFERENCE for f in output.findings)
    assert output.proposed_state.existing_memories[0].status == ProposedMemoryStatus.ACTIVE


def test_unsupported_reject_action_needs_review_without_rejection_processing():
    old = memory("M1")
    output = ConsistencyValidationPipeline().validate(
        result([decision(old, DecisionAction.REJECT, Relationship.UNRELATED)]), retrieval(old)
    )
    assert output.status == ValidationStatus.NEEDS_REVIEW
    assert any(f.finding_type == FindingType.UNSUPPORTED_ACTION for f in output.findings)
    assert output.proposed_state.existing_memories[0].status == ProposedMemoryStatus.ACTIVE
    assert output.proposed_state.incoming_memories == []


def test_decision_and_retrieval_inputs_remain_unchanged():
    old = memory("M1")
    step4, step2 = result([decision(old, DecisionAction.REPLACE, Relationship.CONTRADICTION, target="M1")]), retrieval(old)
    before_step4 = step4.model_dump(mode="json")
    before_step2 = step2.model_dump(mode="json")
    ConsistencyValidationPipeline().validate(step4, step2)
    assert step4.model_dump(mode="json") == before_step4
    assert step2.model_dump(mode="json") == before_step2


@pytest.mark.parametrize("pending", [False, True], ids=["proposed", "pending-review"])
def test_incoming_fact_nested_data_is_independent_across_input_and_output(pending):
    held_memory = memory("M_HOLD")
    decisions = [decision(held_memory, DecisionAction.HOLD)] if pending else []
    step4 = result(decisions, action=None if pending else DecisionAction.ADD)
    step4.incoming_fact["context"] = {
        "environment": {"region": "west"},
        "labels": ["production", {"tier": 1}],
    }

    step2 = retrieval(held_memory) if pending else retrieval()
    output = ConsistencyValidationPipeline().validate(step4, step2)
    proposed_fact = output.proposed_state.incoming_memories[0].incoming_fact
    returned_step4_fact = output.decision_result.incoming_fact

    assert proposed_fact is not step4.incoming_fact
    assert proposed_fact["context"] is not step4.incoming_fact["context"]
    assert proposed_fact["context"]["environment"] is not step4.incoming_fact["context"]["environment"]
    assert proposed_fact["context"]["labels"] is not step4.incoming_fact["context"]["labels"]
    assert proposed_fact["context"]["labels"][1] is not step4.incoming_fact["context"]["labels"][1]
    assert returned_step4_fact["context"] is not step4.incoming_fact["context"]
    assert returned_step4_fact["context"] is not proposed_fact["context"]

    proposed_fact["context"]["environment"]["region"] = "east"
    proposed_fact["context"]["labels"][1]["tier"] = 2
    assert step4.incoming_fact["context"]["environment"]["region"] == "west"
    assert step4.incoming_fact["context"]["labels"][1]["tier"] == 1
    assert returned_step4_fact["context"]["environment"]["region"] == "west"
    assert returned_step4_fact["context"]["labels"][1]["tier"] == 1

    returned_step4_fact["context"]["labels"].append("returned-only")
    assert "returned-only" not in proposed_fact["context"]["labels"]
    assert "returned-only" not in step4.incoming_fact["context"]["labels"]


def test_source_mismatch_is_reported_and_candidate_remains_active():
    old = memory("M1", source_id="S1")
    wrong_source_decision = decision(old, DecisionAction.REPLACE, Relationship.CONTRADICTION, target="M1").model_copy(
        update={"existing_source_id": "S_OTHER"}
    )
    output = ConsistencyValidationPipeline().validate(result([wrong_source_decision]), retrieval(old))
    assert output.status == ValidationStatus.NEEDS_REVIEW
    assert any(f.finding_type == FindingType.MISSING_REFERENCE for f in output.findings)
    assert output.proposed_state.existing_memories[0].status == ProposedMemoryStatus.ACTIVE
