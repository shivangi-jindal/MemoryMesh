from datetime import date, datetime, timezone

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
from memorymesh.execution.execution_pipeline import ExecutionPipeline
from memorymesh.execution.memory_writer import MemoryWriter
from memorymesh.execution.schemas import ExecutionStatus, OperationExecutionStatus
from memorymesh.decision_engine.decision_engine import DecisionEngine
from memorymesh.consistency_validation.validation_pipeline import ConsistencyValidationPipeline
from memorymesh.relationship_detection import DetectionPipeline, Relationship
from memorymesh.retrieval.schemas import MemoryRecord, RankedCandidate, RetrievalResult
from memorymesh.schemas.memory import ExtractedFact, ExtractedFactWithEmbedding
from memorymesh.schemas.source import SourceRecord


class RepositoryStub:
    def __init__(self):
        self.calls = []
        self.review_calls = []

    def store_accepted(self, source, accepted_fact, **kwargs):
        self.calls.append((source, accepted_fact, kwargs))
        return accepted_fact.fact.memory_id

    def store_for_review(self, source, review_item):
        self.review_calls.append((source, review_item))
        return review_item.fact_snapshot.memory_id


def inputs(action, *, validation_status=ValidationStatus.CLEAR, finding=None, replace_target=None):
    source = SourceRecord(
        source_id="S_NEW",
        source_type="direct_user",
        event_date="2026-12-06",
        received_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
    )
    fact = ExtractedFact(
        memory_id="M_NEW",
        text="Server A uses Python 3.12",
        subject="Server A",
        attribute="python_version",
        value="3.12",
        context={"environment": "production"},
        source_id="S_NEW",
    )
    accepted = ExtractedFactWithEmbedding(
        fact=fact,
        embedding=[0.1, 0.2, 0.3],
    )
    decisions = []
    if replace_target:
        decisions.append(CandidateDecision(
            existing_memory_id=replace_target,
            existing_source_id=f"S_{replace_target}",
            existing_source=SourceEvidence(
                source_id=f"S_{replace_target}",
                source_type="direct_user",
                event_date="2026-12-01",
            ),
            relationship=Relationship.CONTRADICTION,
            action=DecisionAction.REPLACE,
            target_memory_id=replace_target,
            status=ProcessingStatus.ACCEPTED,
            reason=f"replace {replace_target}",
        ))
    decision = DecisionResult(
        incoming_memory_id="M_NEW",
        incoming_source_id="S_NEW",
        incoming_source=SourceEvidence(
            source_id="S_NEW",
            source_type="direct_user",
            source_ref=source.source_ref,
            trust_score=source.trust_score,
            event_date="2026-12-06",
            received_at=source.received_at,
        ),
        incoming_fact=fact.model_dump(mode="json"),
        status=ProcessingStatus.ACCEPTED,
        decisions=decisions,
        action=action,
        reason=f"Step 4 {action.value if action is not None else 'candidate decisions'}",
    )
    findings = [finding] if finding else []
    validation = ConsistencyValidationResult(
        status=validation_status,
        proposed_state=ProposedActiveState(),
        findings=findings,
        decision_result=decision.model_copy(deep=True),
    )
    return decision, validation, accepted, source


def test_pipeline_executes_eligible_add_through_existing_writer():
    decision, validation, fact, source = inputs(DecisionAction.ADD)
    repository = RepositoryStub()

    result = ExecutionPipeline(MemoryWriter(repository)).execute(decision, validation, fact, source)

    assert len(repository.calls) == 1
    assert repository.calls[0][2] == {}
    assert result.status == ExecutionStatus.COMPLETED
    assert result.outcomes[0].status == OperationExecutionStatus.SUCCEEDED
    assert result.plan.validation_result is validation


def test_pipeline_executes_eligible_replace_with_exact_target():
    decision, validation, fact, source = inputs(None, replace_target="M_OLD")
    repository = RepositoryStub()

    result = ExecutionPipeline(MemoryWriter(repository)).execute(decision, validation, fact, source)

    assert len(repository.calls) == 1
    assert repository.calls[0][2] == {"supersedes": ["M_OLD"]}
    assert result.status == ExecutionStatus.COMPLETED


def test_pipeline_does_not_write_for_blocked_validation_and_preserves_finding():
    step5_finding = ValidationFinding(
        finding_type=FindingType.ACTIVE_CONTRADICTION,
        incoming_memory_id="M_NEW",
        affected_memory_ids=["M_OLD"],
        related_actions=[DecisionAction.ADD],
        relationships=[Relationship.CONTRADICTION],
        explanation="Active contradiction remains",
    )
    decision, validation, fact, source = inputs(
        DecisionAction.ADD,
        validation_status=ValidationStatus.INCONSISTENT,
        finding=step5_finding,
    )
    repository = RepositoryStub()

    result = ExecutionPipeline(MemoryWriter(repository)).execute(decision, validation, fact, source)

    assert repository.calls == []
    assert result.status == ExecutionStatus.NEEDS_REVIEW
    assert result.outcomes == []
    assert result.plan.validation_result.findings == [step5_finding]
    assert result.review_id == "M_NEW"
    assert len(repository.review_calls) == 1
    assert repository.review_calls[0][1].fact_snapshot.text == fact.fact.text


def test_pipeline_surfaces_failure_to_persist_step5_review():
    class FailingReviewRepository(RepositoryStub):
        def store_for_review(self, _source, _review_item):
            raise RuntimeError("review database unavailable")

    step5_finding = ValidationFinding(
        finding_type=FindingType.REVIEW_REQUIRED,
        incoming_memory_id="M_NEW",
        explanation="Step 5 requires review",
    )
    decision, validation, fact, source = inputs(
        DecisionAction.ADD,
        validation_status=ValidationStatus.NEEDS_REVIEW,
        finding=step5_finding,
    )

    result = ExecutionPipeline(MemoryWriter(FailingReviewRepository())).execute(
        decision, validation, fact, source
    )

    assert result.status == ExecutionStatus.FAILED
    assert result.review_id is None
    assert "review database unavailable" in result.review_error


def run_overlapping_fact_through_pipeline(*, existing_trust, incoming_source_type):
    as_of = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    source = SourceRecord(
        source_id="S_INCOMING",
        source_type=incoming_source_type,
        event_date="2026-12-08",
        received_at=as_of,
    )
    fact = ExtractedFact(
        memory_id="M_INCOMING",
        text="Server A uses Python 3.12 in production starting December 1.",
        subject="Server A",
        attribute="python_version",
        value="3.12",
        context={"environment": "production"},
        valid_from="2026-12-01T00:00:00+00:00",
        valid_until=None,
        created_at=as_of,
        source_id=source.source_id,
    )
    old = MemoryRecord(
        memory_id="M_EXISTING",
        text="Server A uses Python 3.11 in production starting November 15.",
        subject="Server A",
        attribute="python_version",
        value="3.11",
        context={"environment": "production"},
        valid_from=datetime(2026, 11, 15, tzinfo=timezone.utc),
        valid_until=datetime(2026, 12, 10, tzinfo=timezone.utc),
        created_at=datetime(2026, 11, 15, tzinfo=timezone.utc),
        recorded_at=datetime(2026, 11, 15, tzinfo=timezone.utc),
        source_id="S_EXISTING",
        source_type="direct_user",
        source_ref="deployment/old",
        trust_score=existing_trust,
        event_date=date(2026, 11, 15),
        received_at=datetime(2026, 11, 15, tzinfo=timezone.utc),
    )
    candidate = RankedCandidate(
        memory=old,
        matched_by=["entity", "attribute"],
        semantic_similarity=0.9,
        context_match="match",
        relevance_score=0.9,
    )
    retrieval = RetrievalResult(candidates=[candidate], top_k=10, total_unique_candidates=1)
    detection = DetectionPipeline().compare(fact, retrieval)
    decision = DecisionEngine().decide(fact, source, retrieval, detection, as_of=as_of)
    validation = ConsistencyValidationPipeline().validate(decision, retrieval)
    accepted = ExtractedFactWithEmbedding(fact=fact, embedding=[0.1, 0.2, 0.3])
    repository = RepositoryStub()
    execution = ExecutionPipeline(MemoryWriter(repository)).execute(
        decision, validation, accepted, source
    )
    return detection, decision, validation, execution, repository


def test_overlapping_incompatible_fact_flows_to_authorized_replace():
    detection, decision, validation, execution, repository = run_overlapping_fact_through_pipeline(
        existing_trust=0.3,
        incoming_source_type="direct_user",
    )

    assert detection.comparisons[0].relationship == Relationship.CONTRADICTION
    assert decision.decisions[0].action == DecisionAction.REPLACE
    assert validation.status == ValidationStatus.CLEAR
    assert execution.status == ExecutionStatus.COMPLETED
    assert repository.calls[0][2] == {"supersedes": ["M_EXISTING"]}


def test_overlapping_incompatible_fact_that_fails_existing_policy_is_held_without_write():
    detection, decision, validation, execution, repository = run_overlapping_fact_through_pipeline(
        existing_trust=0.95,
        incoming_source_type="third_party",
    )

    assert detection.comparisons[0].relationship == Relationship.CONTRADICTION
    assert decision.decisions[0].action == DecisionAction.HOLD
    assert validation.status == ValidationStatus.NEEDS_REVIEW
    assert execution.status == ExecutionStatus.NEEDS_REVIEW
    assert repository.calls == []
    assert execution.review_id == "M_INCOMING"
    assert len(repository.review_calls) == 1
    assert repository.review_calls[0][1].reason
