from datetime import date, datetime, timedelta, timezone

import pytest

from memorymesh.consistency_validation import ConsistencyValidationPipeline, ValidationStatus
from memorymesh.decision_engine import DecisionAction, DecisionEngine, ProcessingStatus
from memorymesh.decision_support.score_calculator import ScoreCalculator
from memorymesh.execution import ExecutionPlanner
from memorymesh.relationship_detection import DetectionPipeline, Relationship
from memorymesh.relationship_detection.schemas import (
    CheckResult,
    Comparison,
    ComparisonChecks,
    DetectionResult,
)
from memorymesh.retrieval.schemas import MemoryRecord, RankedCandidate, RetrievalResult
from memorymesh.schemas.memory import ExtractedFact, ExtractedFactWithEmbedding, FactCertainty
from memorymesh.schemas.source import SourceRecord


NOW = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)


def incoming(
    *, value="3.12", source_id="S_NEW", memory_id="M_NEW", valid_from=None,
    context=None, attribute="python_version", text=None,
):
    valid_from = valid_from if valid_from is not None else (NOW - timedelta(days=1)).isoformat()
    value_text = text if text is not None else f"Server A uses Python {value} in production."
    return ExtractedFact(
        memory_id=memory_id,
        text=value_text,
        subject="Server A",
        attribute=attribute,
        value=value,
        context=context if context is not None else {"environment": "production"},
        valid_from=valid_from,
        source_id=source_id,
    )


def source(source_id="S_NEW", source_type="direct_user", **kwargs):
    return SourceRecord(
        source_id=source_id,
        source_type=source_type,
        event_date="2026-12-04",
        received_at=NOW,
        **kwargs,
    )


def existing(
    *, memory_id="M_OLD", source_id="S_OLD", value="3.10", trust=0.5,
    valid_from=None, recorded_at=None, context=None, attribute="python_version",
    subject="Server A",
):
    return MemoryRecord(
        memory_id=memory_id,
        text=f"{subject} uses Python {value} in production",
        subject=subject,
        attribute=attribute,
        value=value,
        context=context if context is not None else {"environment": "production"},
        valid_from=valid_from if valid_from is not None else NOW - timedelta(days=60),
        valid_until=None,
        recorded_at=recorded_at if recorded_at is not None else NOW - timedelta(days=60),
        source_id=source_id,
        source_type="third_party",
        source_ref=f"source/{source_id}",
        trust_score=trust,
        event_date=date(2026, 10, 6),
        received_at=NOW - timedelta(days=60),
    )


def candidate(memory, score=0.9):
    return RankedCandidate(
        memory=memory,
        matched_by=["entity", "attribute"],
        semantic_similarity=0.9,
        context_match="match",
        relevance_score=score,
    )


def pipeline_inputs(fact, source_record, *memories):
    retrieval = RetrievalResult(
        candidates=[candidate(item, 1 / (index + 1)) for index, item in enumerate(memories)],
        top_k=1,
        total_unique_candidates=len(memories),
    )
    detection = DetectionPipeline().compare(fact, retrieval)
    return retrieval, detection


def decide(fact, source_record, *memories, as_of=NOW, forced_relationship=None):
    retrieval, detection = pipeline_inputs(fact, source_record, *memories)
    if forced_relationship is not None:
        detection = DetectionResult(
            new_memory_id=fact.memory_id,
            new_source_id=source_record.source_id,
            comparisons=[
                Comparison(
                    existing_memory_id=item.memory_id,
                    existing_source_id=item.source_id,
                    existing_source={
                        "source_type": item.source_type,
                        "source_ref": item.source_ref,
                        "trust_score": item.trust_score,
                        "event_date": item.event_date.isoformat(),
                        "received_at": item.received_at.isoformat(),
                    },
                    relationship=forced_relationship,
                    checks=ComparisonChecks(
                        entity=CheckResult.MATCH,
                        attribute=CheckResult.MATCH,
                        context=CheckResult.MATCH,
                        value=CheckResult.INCOMPATIBLE,
                        temporal=CheckResult.OVERLAP,
                    ),
                    reason="test relationship override",
                )
                for item in memories
            ],
        )
    return DecisionEngine().decide(fact, source_record, retrieval, detection, as_of=as_of)


def test_no_candidates_returns_add():
    fact = incoming()
    source_record = source()
    result = decide(fact, source_record)
    assert result.action == DecisionAction.ADD
    assert result.status == ProcessingStatus.ACCEPTED


def test_uncertain_fact_is_held_for_review_before_candidate_decisions():
    fact = incoming(value="3.13", text="Server A might use Python 3.13.")
    fact.certainty = FactCertainty.UNCERTAIN
    source_record = source()
    retrieval, detection = pipeline_inputs(fact, source_record, existing())

    result = DecisionEngine().decide(fact, source_record, retrieval, detection)

    assert result.action == DecisionAction.HOLD
    assert result.status == ProcessingStatus.REVIEW
    assert result.decisions == []
    assert "uncertain" in result.reason.lower()


def test_consistent_fact_retains_memory_and_proposes_source_attachment():
    fact = incoming(value="3.10")
    old = existing(value="3.10")
    result = decide(fact, source(), old)
    item = result.decisions[0]
    assert item.action == DecisionAction.RETAIN
    assert item.target_memory_id == old.memory_id
    assert item.source_to_attach.source_id == "S_NEW"
    assert item.source_to_attach.trust_score == pytest.approx(0.95)


def test_attaching_lower_trust_source_does_not_change_existing_score_or_memory():
    fact = incoming(value="3.10", source_id="S_LOW")
    old = existing(value="3.10", trust=0.9)
    incoming_source = source("S_LOW", "third_party")
    before = ScoreCalculator().calculate_old(old, as_of=NOW).score
    result = decide(fact, incoming_source, old)
    after = ScoreCalculator().calculate_old(old, as_of=NOW).score
    assert result.decisions[0].action == DecisionAction.RETAIN
    assert result.decisions[0].source_to_attach.trust_score == pytest.approx(0.5)
    assert before == after
    assert old.trust_score == pytest.approx(0.9)


def test_related_contexts_coexist_as_add():
    fact = incoming(context={"environment": "production"})
    old = existing(context={"environment": "staging"})
    result = decide(fact, source(), old)
    assert result.decisions[0].relationship == Relationship.RELATED
    assert result.decisions[0].action == DecisionAction.ADD


def test_unrelated_candidate_does_not_block_add():
    fact = incoming()
    old = existing(subject="Server B")
    result = decide(fact, source(), old)
    assert result.decisions[0].relationship == Relationship.UNRELATED
    assert result.decisions[0].action == DecisionAction.ADD


def test_multiple_unrelated_candidates_without_canonical_match_still_add():
    fact = incoming()
    first = existing(memory_id="M_UNRELATED_1", subject="Server B")
    second = existing(memory_id="M_UNRELATED_2", source_id="S_2", subject="Server C")

    result = decide(fact, source(), first, second)

    assert [item.relationship for item in result.decisions] == [
        Relationship.UNRELATED,
        Relationship.UNRELATED,
    ]
    assert [item.action for item in result.decisions] == [
        DecisionAction.ADD,
        DecisionAction.ADD,
    ]


def test_consistent_canonical_suppresses_adds_from_multiple_unrelated_candidates():
    fact = incoming(value="3.12.2", context={"environment": "development"}).model_copy(
        update={
            "subject": "development server",
            "text": "The development server uses Python 3.12.2.",
        }
    )
    source_record = source()
    canonical = existing(
        memory_id="M_DEV_CANONICAL",
        source_id="S_DEV_CANONICAL",
        subject="development server",
        value="3.12.2",
        context={"environment": "development"},
    )
    unrelated_database = existing(
        memory_id="M_PROD_DATABASE",
        source_id="S_PROD_DATABASE",
        subject="production server",
        attribute="database",
        value="PostgreSQL",
        context={"environment": "production"},
    )
    unrelated_python = existing(
        memory_id="M_PROD_PYTHON",
        source_id="S_PROD_PYTHON",
        subject="production server",
        value="3.12.2",
        context={"environment": "production"},
    )
    retrieval, detection = pipeline_inputs(
        fact, source_record, canonical, unrelated_database, unrelated_python
    )

    assert [item.relationship for item in detection.comparisons] == [
        Relationship.CONSISTENT,
        Relationship.UNRELATED,
        Relationship.UNRELATED,
    ]

    decisions = DecisionEngine().decide(
        fact, source_record, retrieval, detection, as_of=NOW
    )
    assert [item.action for item in decisions.decisions] == [
        DecisionAction.RETAIN,
        DecisionAction.RETAIN,
        DecisionAction.RETAIN,
    ]
    assert decisions.decisions[0].source_to_attach.source_id == source_record.source_id
    assert all(item.source_to_attach is None for item in decisions.decisions[1:])
    assert all(item.target_memory_id is None for item in decisions.decisions[1:])

    validation = ConsistencyValidationPipeline().validate(decisions, retrieval)
    assert validation.status == ValidationStatus.CLEAR
    assert validation.findings == []

    accepted_fact = ExtractedFactWithEmbedding(fact=fact, embedding=[0.1, 0.2, 0.3])
    plan = ExecutionPlanner().plan(
        decisions,
        validation,
        accepted_fact=accepted_fact,
        source_record=source_record,
    )
    assert plan.operations == []
    assert [attachment.memory_id for attachment in plan.source_attachments] == [canonical.memory_id]


def test_uncertain_relationship_holds_for_review():
    result = decide(incoming(), source(), existing(context={}),)
    assert result.decisions[0].action == DecisionAction.HOLD
    assert result.decisions[0].status == ProcessingStatus.REVIEW


def test_newer_higher_scoring_contradiction_replaces():
    old = existing(trust=0.5, valid_from=NOW - timedelta(days=60))
    fact = incoming(value="3.12", valid_from=(NOW - timedelta(days=1)).isoformat())
    result = decide(fact, source("S_NEW", "direct_user"), old)
    item = result.decisions[0]
    assert item.relationship == Relationship.CONTRADICTION
    assert item.action == DecisionAction.REPLACE
    assert item.target_memory_id == old.memory_id
    assert item.incoming_score.score == pytest.approx(0.95)
    assert item.existing_score.score == pytest.approx(0.5 * 2 ** (-60 / 30))
    assert item.timestamp_comparison.incoming_is_newer is True


def test_future_dated_contradiction_can_be_approved_for_its_effective_time():
    old = existing(
        trust=0.5,
        valid_from=NOW - timedelta(days=60),
    )
    effective_at = datetime(2030, 1, 15, 9, tzinfo=timezone.utc)
    fact = incoming(value="3.12", valid_from=effective_at.isoformat())

    result = decide(fact, source("S_NEW", "direct_user"), old, as_of=NOW)

    decision = result.decisions[0]
    assert decision.relationship == Relationship.CONTRADICTION
    assert decision.action == DecisionAction.REPLACE
    assert decision.target_memory_id == old.memory_id
    assert decision.timestamp_comparison.incoming_timestamp == effective_at


def test_newer_but_lower_scoring_contradiction_holds():
    old = existing(trust=0.95, valid_from=NOW - timedelta(days=1))
    fact = incoming(valid_from=NOW.isoformat())
    result = decide(fact, source("S_NEW", "third_party"), old)
    assert result.decisions[0].action == DecisionAction.HOLD
    assert result.decisions[0].status == ProcessingStatus.REVIEW


def test_higher_scoring_but_older_contradiction_holds():
    old = existing(trust=0.4, valid_from=NOW - timedelta(days=1))
    fact = incoming(valid_from=(NOW - timedelta(days=2)).isoformat())
    result = decide(fact, source("S_NEW", "direct_user"), old)
    assert result.decisions[0].action == DecisionAction.HOLD
    assert result.decisions[0].timestamp_comparison.incoming_is_newer is False


def test_equal_scores_hold_because_replacement_requires_strictly_greater_score():
    old = existing(trust=0.95, valid_from=NOW - timedelta(hours=1))
    fact = incoming(valid_from=NOW.isoformat())
    decayed_old_score = 0.95 * 2 ** (-1 / (24 * 30))
    result = decide(fact, source("S_NEW", "direct_user", trust_score=decayed_old_score), old)
    assert result.decisions[0].incoming_score.score == pytest.approx(result.decisions[0].existing_score.score)
    assert result.decisions[0].action == DecisionAction.HOLD


def test_missing_source_trust_holds_contradiction():
    old = existing(trust=0.5)
    fact = incoming()
    result = decide(fact, source("S_NEW", "unknown_type"), old)
    item = result.decisions[0]
    assert item.action == DecisionAction.HOLD
    assert item.incoming_score.score is None
    assert item.incoming_score.status == "missing_trust"


def test_missing_timestamp_holds_even_if_score_policy_is_stable():
    old = existing(attribute="founding_date", value="2000-01-01", trust=0.5).model_copy(
        update={"valid_from": None, "recorded_at": None}
    )
    fact = incoming(attribute="founding_date", value="2001-01-01")
    result = decide(fact, source(), old, forced_relationship=Relationship.CONTRADICTION)
    assert result.decisions[0].action == DecisionAction.HOLD
    assert result.decisions[0].timestamp_comparison.incoming_is_newer is None


def test_unconfigured_attribute_holds_contradiction():
    old = existing(attribute="custom_property", value="old", trust=0.5)
    fact = incoming(attribute="custom_property", value="new")
    result = decide(fact, source(), old, forced_relationship=Relationship.CONTRADICTION)
    assert result.decisions[0].action == DecisionAction.HOLD
    assert result.decisions[0].existing_score.status == "unknown_attribute"


def test_invalid_incoming_fact_is_rejected_and_preserved_for_audit():
    raw = {
        "memory_id": "M_BAD", "source_id": "S_NEW", "text": "unsupported statement",
        "subject": "Server A", "attribute": "python_version", "value": "3.12",
        "context": {},
    }
    result = DecisionEngine().decide(raw, source(), RetrievalResult(candidates=[], top_k=1, total_unique_candidates=0),
                                     DetectionResult(new_memory_id="M_BAD", new_source_id="S_NEW"))
    assert result.action == DecisionAction.REJECT
    assert result.status == ProcessingStatus.REJECTED
    assert result.incoming_fact["text"] == "unsupported statement"
    assert result.incoming_source.source_id == "S_NEW"


def test_candidates_receive_independent_decisions():
    old_replace = existing(memory_id="M_REPLACE", source_id="S_REPLACE", trust=0.3,
                           valid_from=NOW - timedelta(days=100))
    old_hold = existing(memory_id="M_HOLD", source_id="S_HOLD", trust=0.95,
                        valid_from=NOW - timedelta(days=1))
    fact = incoming()
    result = decide(fact, source(), old_replace, old_hold)
    assert [item.action for item in result.decisions] == [DecisionAction.REPLACE, DecisionAction.HOLD]
    assert result.status == ProcessingStatus.REVIEW
    assert {item.existing_memory_id for item in result.decisions} == {"M_REPLACE", "M_HOLD"}


def test_replacement_proposal_preserves_old_memory_and_incoming_history_fields():
    old = existing(valid_from=NOW - timedelta(days=60))
    fact = incoming(valid_from=NOW.isoformat())
    old_snapshot = old.model_dump()
    result = decide(fact, source(), old)
    item = result.decisions[0]
    assert item.action == DecisionAction.REPLACE
    assert item.target_memory_id == "M_OLD"
    assert old.model_dump() == old_snapshot
    assert result.incoming_fact["text"] == fact.text
    assert result.incoming_fact["valid_from"] == fact.valid_from


def test_each_supporting_source_retains_its_individual_trust_value():
    old = existing(value="3.10", trust=0.91)
    fact = incoming(value="3.10", source_id="S_SUPPORT")
    result = decide(fact, source("S_SUPPORT", "third_party"), old)
    item = result.decisions[0]
    assert item.existing_source.trust_score == pytest.approx(0.91)
    assert item.source_to_attach.trust_score == pytest.approx(0.5)


def test_missing_step3_candidate_comparison_fails_safe_to_hold():
    fact = incoming()
    source_record = source()
    retrieval, _ = pipeline_inputs(fact, source_record, existing())
    detection = DetectionResult(new_memory_id=fact.memory_id, new_source_id=source_record.source_id)
    result = DecisionEngine().decide(fact, source_record, retrieval, detection, as_of=NOW)
    assert result.decisions[0].action == DecisionAction.HOLD
    assert result.decisions[0].status == ProcessingStatus.REVIEW
