from datetime import datetime, timezone

import pytest

from memorymesh.consistency_validation.schemas import (
    ConsistencyValidationResult,
    FindingType,
    ProposedActiveState,
    ValidationFinding,
    ValidationStatus,
)
from memorymesh.decision_engine.schemas import (
    CandidateDecision,
    DecisionAction,
    DecisionResult,
    ProcessingStatus,
    SourceEvidence,
)
from memorymesh.execution import ExecutionPlanner, PlanEligibility
from memorymesh.relationship_detection.schemas import Relationship
from memorymesh.schemas.memory import ExtractedFact, ExtractedFactWithEmbedding, FactCertainty
from memorymesh.schemas.source import SourceRecord


def payload():
    fact = ExtractedFact(
        memory_id="M_NEW",
        text="Server A uses Python 3.12",
        subject="Server A",
        attribute="python_version",
        value="3.12",
        context={"environment": "production"},
        source_id="S_NEW",
    )
    source = SourceRecord(
        source_id="S_NEW",
        source_type="direct_user",
        event_date="2026-12-06",
        received_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
    )
    return ExtractedFactWithEmbedding(
        fact=fact,
        embedding=[0.1, 0.2, 0.3],
    ), source


def candidate_decision(memory_id, action, *, target=None, reason=None, relationship=None):
    source_id = f"S_{memory_id}"
    return CandidateDecision(
        existing_memory_id=memory_id,
        existing_source_id=source_id,
        existing_source=SourceEvidence(
            source_id=source_id,
            source_type="direct_user",
            event_date="2026-12-01",
        ),
        relationship=relationship or (
            Relationship.CONTRADICTION if action == DecisionAction.REPLACE else Relationship.RELATED
        ),
        action=action,
        target_memory_id=(memory_id if action == DecisionAction.RETAIN and target is None else target),
        source_to_attach=(
            SourceEvidence(
                source_id="S_NEW",
                source_type="direct_user",
                trust_score=0.95,
                event_date="2026-12-06",
                received_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
            )
            if action == DecisionAction.RETAIN else None
        ),
        status=ProcessingStatus.REVIEW if action == DecisionAction.HOLD else ProcessingStatus.ACCEPTED,
        reason=reason or f"{action.value} reason for {memory_id}",
    )


def decision_result(decisions=(), *, action=None):
    fact, _ = payload()
    return DecisionResult(
        incoming_memory_id=fact.fact.memory_id,
        incoming_source_id=fact.fact.source_id,
        incoming_source=SourceEvidence(
            source_id="S_NEW",
            source_type="direct_user",
            source_ref=None,
            trust_score=0.95,
            event_date="2026-12-06",
            received_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        ),
        incoming_fact=fact.fact.model_dump(mode="json"),
        status=ProcessingStatus.REVIEW if any(d.action == DecisionAction.HOLD for d in decisions) else ProcessingStatus.ACCEPTED,
        decisions=list(decisions),
        action=action,
        reason="top-level Step 4 reason",
    )


def validation_result(decision, status=ValidationStatus.CLEAR, findings=()):
    return ConsistencyValidationResult(
        status=status,
        proposed_state=ProposedActiveState(),
        findings=list(findings),
        decision_result=decision.model_copy(deep=True),
    )


def finding(kind, memory_ids=(), actions=()):
    return ValidationFinding(
        finding_type=kind,
        incoming_memory_id="M_NEW",
        affected_memory_ids=list(memory_ids),
        related_actions=list(actions),
        explanation=f"Step 5 finding: {kind.value}",
    )


def plan_for(decision, validation):
    fact, source = payload()
    return ExecutionPlanner().plan(
        decision,
        validation,
        accepted_fact=fact,
        source_record=source,
    )


def test_add_plans_one_store_for_incoming_fact():
    step4 = decision_result(action=DecisionAction.ADD)
    plan = plan_for(step4, validation_result(step4))

    assert plan.eligibility == PlanEligibility.ELIGIBLE
    assert len(plan.operations) == 1
    assert plan.operations[0].memory_id == "M_NEW"
    assert plan.operations[0].supersedes == []
    assert plan.operations[0].reason == "top-level Step 4 reason"


def test_uncertain_fact_cannot_be_planned_as_confirmed_memory_write():
    step4 = decision_result(action=DecisionAction.ADD)
    step4.incoming_fact["certainty"] = FactCertainty.UNCERTAIN.value
    step5 = validation_result(step4)
    accepted_fact, source = payload()
    accepted_fact.fact.certainty = FactCertainty.UNCERTAIN

    with pytest.raises(ValueError, match="Uncertain facts cannot be planned"):
        ExecutionPlanner().plan(
            step4, step5, accepted_fact=accepted_fact, source_record=source
        )


def test_replace_plans_store_and_exact_superseded_memory():
    step4 = decision_result([
        candidate_decision("M1", DecisionAction.REPLACE, target="M1", reason="replace M1")
    ])
    plan = plan_for(step4, validation_result(step4))

    assert len(plan.operations) == 1
    assert plan.operations[0].supersedes == ["M1"]
    assert "replace M1" in plan.operations[0].reason


def test_retain_plans_only_a_source_attribution_attachment():
    step4 = decision_result([candidate_decision("M1", DecisionAction.RETAIN)])
    plan = plan_for(step4, validation_result(step4))

    assert plan.eligibility == PlanEligibility.ELIGIBLE
    assert plan.operations == []
    assert len(plan.source_attachments) == 1
    assert plan.source_attachments[0].memory_id == "M1"
    assert plan.source_attachments[0].source_record.source_id == "S_NEW"


def test_hold_and_needs_review_produce_no_active_store_and_keep_findings():
    hold = candidate_decision("M1", DecisionAction.HOLD)
    step4 = decision_result([hold])
    review = finding(FindingType.REVIEW_REQUIRED, ["M1"], [DecisionAction.HOLD])
    step5 = validation_result(step4, ValidationStatus.NEEDS_REVIEW, [review])
    plan = plan_for(step4, step5)

    assert plan.eligibility == PlanEligibility.NEEDS_REVIEW
    assert plan.operations == []
    assert plan.validation_result.findings == [review]
    assert plan.validation_result.decision_result.decisions == [hold]


def test_inconsistent_validation_blocks_all_operations_and_preserves_findings():
    step4 = decision_result([
        candidate_decision("M1", DecisionAction.REPLACE, target="M1"),
        candidate_decision(
            "M2", DecisionAction.HOLD, relationship=Relationship.CONTRADICTION
        ),
    ])
    conflict = finding(FindingType.ACTIVE_CONTRADICTION, ["M2"], [DecisionAction.HOLD])
    step5 = validation_result(step4, ValidationStatus.INCONSISTENT, [conflict])
    plan = plan_for(step4, step5)

    assert plan.eligibility == PlanEligibility.BLOCKED
    assert plan.operations == []
    assert plan.validation_result.findings == [conflict]
    assert [decision.action for decision in plan.validation_result.decision_result.decisions] == [
        DecisionAction.REPLACE,
        DecisionAction.HOLD,
    ]


def test_multiple_candidate_decisions_map_to_one_fact_and_preserve_reasons():
    step4 = decision_result([
        candidate_decision("M1", DecisionAction.REPLACE, target="M1", reason="replace old version"),
        candidate_decision("M2", DecisionAction.ADD, reason="add from candidate M2"),
    ])
    plan = plan_for(step4, validation_result(step4))

    assert len(plan.operations) == 1
    assert plan.operations[0].memory_id == "M_NEW"
    assert plan.operations[0].supersedes == ["M1"]
    assert "replace old version" in plan.operations[0].reason
    assert "add from candidate M2" in plan.operations[0].reason
    assert plan.validation_result.decision_result.decisions == step4.decisions


def test_planner_rejects_decision_result_different_from_step5_input():
    step4 = decision_result(action=DecisionAction.ADD)
    mismatched = decision_result(action=None)
    step5 = validation_result(mismatched)
    fact, source = payload()

    with pytest.raises(ValueError, match="does not match the result validated by Step 5"):
        ExecutionPlanner().plan(step4, step5, accepted_fact=fact, source_record=source)


@pytest.mark.parametrize(
    ("field", "changed_value"),
    [
        ("text", "A different fact text"),
        ("subject", "Server B"),
        ("attribute", "database"),
        ("value", "3.14"),
        ("context", {"environment": "staging"}),
        ("valid_from", "2026-12-01T00:00:00+00:00"),
        ("valid_until", "2027-01-01T00:00:00+00:00"),
        ("created_at", "2026-12-06T00:00:00+00:00"),
        ("expired_at", "2026-12-07T00:00:00+00:00"),
    ],
)
def test_planner_rejects_fact_payload_mismatch_even_when_memory_and_source_ids_match(field, changed_value):
    step4 = decision_result(action=DecisionAction.ADD)
    step4.incoming_fact[field] = changed_value
    step5 = validation_result(step4)
    accepted_fact, source = payload()

    assert step4.incoming_memory_id == accepted_fact.fact.memory_id
    assert step4.incoming_source_id == accepted_fact.fact.source_id
    with pytest.raises(ValueError, match="complete incoming fact snapshot"):
        ExecutionPlanner().plan(
            step4, step5, accepted_fact=accepted_fact, source_record=source
        )


def test_planner_rejects_fact_source_identity_mismatch():
    step4 = decision_result(action=DecisionAction.ADD)
    step4.incoming_fact["source_id"] = "S_OTHER"
    step5 = validation_result(step4)
    accepted_fact, source = payload()

    assert step4.incoming_memory_id == accepted_fact.fact.memory_id
    with pytest.raises(ValueError, match="complete incoming fact snapshot"):
        ExecutionPlanner().plan(
            step4, step5, accepted_fact=accepted_fact, source_record=source
        )
