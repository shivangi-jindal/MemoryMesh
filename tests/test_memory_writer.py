from datetime import datetime, timezone

import pytest

from memorymesh.consistency_validation.schemas import (
    ConsistencyValidationResult,
    FindingType,
    ProposedActiveState,
    ValidationFinding,
    ValidationStatus,
)
from memorymesh.decision_engine.schemas import DecisionAction, DecisionResult, ProcessingStatus, SourceEvidence
from memorymesh.execution.memory_writer import MemoryWriter
from memorymesh.execution.schemas import (
    ExecutionPlan,
    ExecutionStatus,
    OperationExecutionStatus,
    PlanEligibility,
    PlannedMemoryOperation,
)
from memorymesh.schemas.memory import ExtractedFact, ExtractedFactWithEmbedding
from memorymesh.schemas.source import SourceRecord


class RepositoryStub:
    def __init__(self, failing_memory_ids=(), fail_review=False):
        self.calls = []
        self.review_calls = []
        self.failing_memory_ids = set(failing_memory_ids)
        self.fail_review = fail_review

    def store_accepted(self, source, accepted_fact, **kwargs):
        memory_id = accepted_fact.fact.memory_id
        self.calls.append((source, accepted_fact, kwargs))
        if memory_id in self.failing_memory_ids:
            raise RuntimeError(f"failed {memory_id}")
        return memory_id

    def store_for_review(self, source, review_item):
        if self.fail_review:
            raise RuntimeError("review store unavailable")
        self.review_calls.append((source, review_item))
        return review_item.fact_snapshot.memory_id


def operation(memory_id="M_NEW", *, supersedes=(), eligibility=PlanEligibility.ELIGIBLE):
    source_id = f"S_{memory_id}"
    fact = ExtractedFact(
        memory_id=memory_id,
        text=f"Memory {memory_id}",
        subject="Server A",
        attribute="python_version",
        value="3.12",
        source_id=source_id,
    )
    return PlannedMemoryOperation(
        memory_id=memory_id,
        eligibility=eligibility,
        source_record=SourceRecord(
            source_id=source_id,
            source_type="direct_user",
            event_date="2026-12-06",
            received_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        ),
        accepted_fact=ExtractedFactWithEmbedding(
            fact=fact,
            embedding=[0.1, 0.2, 0.3],
        ),
        supersedes=list(supersedes),
        reason="approved operation",
    )


def plan(*operations, eligibility=PlanEligibility.ELIGIBLE, validation_status=ValidationStatus.CLEAR,
         decision_action=DecisionAction.ADD):
    decision = DecisionResult(
        incoming_memory_id="M_NEW",
        incoming_source_id="S_M_NEW",
        incoming_source=SourceEvidence(
            source_id="S_M_NEW",
            source_type="direct_user",
            event_date="2026-12-06",
            received_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        ),
        incoming_fact={"memory_id": "M_NEW", "source_id": "S_M_NEW"},
        status=ProcessingStatus.ACCEPTED,
        action=decision_action,
        reason="input decision reason",
    )
    findings = []
    if validation_status == ValidationStatus.INCONSISTENT:
        findings.append(ValidationFinding(
            finding_type=FindingType.ACTIVE_CONTRADICTION,
            incoming_memory_id="M_NEW",
            explanation="Step 5 found an active contradiction",
        ))
    validation = ConsistencyValidationResult(
        status=validation_status,
        proposed_state=ProposedActiveState(),
        findings=findings,
        decision_result=decision.model_copy(deep=True),
    )
    return ExecutionPlan(
        eligibility=eligibility,
        validation_result=validation,
        operations=list(operations),
    )


def test_add_delegates_to_repository_without_superseded_ids():
    repository = RepositoryStub()
    execution_plan = plan(operation())

    result = MemoryWriter(repository).execute(execution_plan)

    assert len(repository.calls) == 1
    assert repository.calls[0][2] == {}
    assert result.outcomes[0].status == OperationExecutionStatus.SUCCEEDED
    assert result.status == ExecutionStatus.COMPLETED


def test_replace_delegates_exact_superseded_ids_to_repository():
    repository = RepositoryStub()
    execution_plan = plan(operation(supersedes=["M_OLD_1", "M_OLD_2"]))

    result = MemoryWriter(repository).execute(execution_plan)

    assert repository.calls[0][2] == {"supersedes": ["M_OLD_1", "M_OLD_2"]}
    assert result.outcomes[0].status == OperationExecutionStatus.SUCCEEDED


def test_retain_and_hold_plans_without_operations_do_not_write():
    for action in (DecisionAction.RETAIN, DecisionAction.HOLD):
        repository = RepositoryStub()
        execution_plan = plan(
            eligibility=PlanEligibility.ELIGIBLE,
            validation_status=(ValidationStatus.NEEDS_REVIEW if action == DecisionAction.HOLD else ValidationStatus.CLEAR),
            decision_action=action,
        )

        result = MemoryWriter(repository).execute(execution_plan)

        assert repository.calls == []
        assert result.outcomes == []
        assert result.status == ExecutionStatus.NOT_STARTED
        assert result.plan is execution_plan


def test_non_eligible_plan_skips_operations_and_preserves_validation():
    repository = RepositoryStub()
    execution_plan = plan(
        operation(),
        eligibility=PlanEligibility.BLOCKED,
        validation_status=ValidationStatus.INCONSISTENT,
    )

    result = MemoryWriter(repository).execute(execution_plan)

    assert repository.calls == []
    assert result.outcomes[0].status == OperationExecutionStatus.SKIPPED
    assert result.status == ExecutionStatus.NOT_STARTED
    assert result.plan is execution_plan
    assert result.plan.validation_result.findings == execution_plan.validation_result.findings


def test_needs_review_validation_skips_even_if_plan_flag_is_incorrectly_eligible():
    repository = RepositoryStub()
    execution_plan = plan(
        operation(),
        eligibility=PlanEligibility.ELIGIBLE,
        validation_status=ValidationStatus.NEEDS_REVIEW,
    )

    result = MemoryWriter(repository).execute(execution_plan)

    assert repository.calls == []
    assert result.outcomes[0].status == OperationExecutionStatus.SKIPPED
    assert result.status == ExecutionStatus.NOT_STARTED


def test_non_eligible_operation_is_skipped_in_otherwise_eligible_plan():
    repository = RepositoryStub()
    execution_plan = plan(operation(eligibility=PlanEligibility.NEEDS_REVIEW))

    result = MemoryWriter(repository).execute(execution_plan)

    assert repository.calls == []
    assert result.outcomes[0].status == OperationExecutionStatus.SKIPPED
    assert result.status == ExecutionStatus.NOT_STARTED


def test_repository_failure_is_reported_and_later_operations_continue():
    repository = RepositoryStub(failing_memory_ids={"M_BAD"})
    execution_plan = plan(operation("M_BAD"), operation("M_GOOD"))

    result = MemoryWriter(repository).execute(execution_plan)

    assert len(repository.calls) == 2
    assert [outcome.status for outcome in result.outcomes] == [
        OperationExecutionStatus.FAILED,
        OperationExecutionStatus.SUCCEEDED,
    ]
    assert result.outcomes[0].error == "failed M_BAD"
    assert result.status == ExecutionStatus.PARTIAL


@pytest.mark.parametrize(
    "review_reason",
    [
        "replacement interval overlaps a stored memory; review required",
        "A memory already exists with this effective start; review required",
    ],
)
def test_invalid_or_same_start_interval_is_persisted_for_review(review_reason):
    from memorymesh.database.memory_repository import InvalidMemoryIntervalError

    class InvalidIntervalRepository(RepositoryStub):
        def store_accepted(self, source, accepted_fact, **kwargs):
            raise InvalidMemoryIntervalError(review_reason)

    repository = InvalidIntervalRepository()
    result = MemoryWriter(repository).execute(
        plan(operation("M_REPLACE", supersedes=["M_OLD"]))
    )

    assert result.outcomes[0].status == OperationExecutionStatus.REVIEW_REQUIRED
    assert result.status == ExecutionStatus.NEEDS_REVIEW
    assert "review required" in result.outcomes[0].error
    assert result.outcomes[0].review_id == "M_REPLACE"
    assert repository.review_calls[0][1].reason == review_reason


def test_review_persistence_failure_is_reported_as_failed_execution():
    from memorymesh.database.memory_repository import InvalidMemoryIntervalError

    class InvalidIntervalRepository(RepositoryStub):
        def store_accepted(self, source, accepted_fact, **kwargs):
            raise InvalidMemoryIntervalError("overlap requires review")

    repository = InvalidIntervalRepository(fail_review=True)
    result = MemoryWriter(repository).execute(
        plan(operation("M_REVIEW_FAILURE", supersedes=["M_OLD"]))
    )

    assert result.status == ExecutionStatus.FAILED
    assert result.outcomes[0].status == OperationExecutionStatus.FAILED
    assert "review persistence failed" in result.outcomes[0].error.lower()
