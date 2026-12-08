from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from memorymesh.consistency_validation.schemas import (
    ConsistencyValidationResult,
    ProposedActiveState,
    ValidationStatus,
)
from memorymesh.decision_engine.schemas import (
    DecisionResult,
    ProcessingStatus,
    SourceEvidence,
)
from memorymesh.execution.schemas import (
    ExecutionPlan,
    ExecutionResult,
    ExecutionStatus,
    MemoryExecutionOutcome,
    OperationExecutionStatus,
    PlanEligibility,
    PlannedMemoryOperation,
)
from memorymesh.schemas.memory import ExtractedFact, ExtractedFactWithEmbedding
from memorymesh.schemas.source import SourceRecord


def validation_result():
    return ConsistencyValidationResult(
        status=ValidationStatus.CLEAR,
        proposed_state=ProposedActiveState(),
        findings=[],
        decision_result=DecisionResult(
            incoming_memory_id="M_NEW",
            incoming_source_id="S_NEW",
            incoming_source=SourceEvidence(
                source_id="S_NEW",
                source_type="direct_user",
                event_date="2026-12-06",
            ),
            incoming_fact={"memory_id": "M_NEW", "value": "3.12"},
            status=ProcessingStatus.ACCEPTED,
            reason="accepted by earlier pipeline stages",
        ),
    )


def planned_operation():
    fact = ExtractedFact(
        memory_id="M_NEW",
        text="Server A uses Python 3.12",
        subject="Server A",
        attribute="python_version",
        value="3.12",
        source_id="S_NEW",
    )
    return PlannedMemoryOperation(
        memory_id="M_NEW",
        eligibility=PlanEligibility.ELIGIBLE,
        source_record=SourceRecord(
            source_id="S_NEW",
            source_type="direct_user",
            event_date="2026-12-06",
            received_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        ),
        accepted_fact=ExtractedFactWithEmbedding(
            fact=fact,
            embedding=[0.1, 0.2],
        ),
        supersedes=["M_OLD"],
        reason="Step 5 returned CLEAR",
    )


def test_execution_plan_reuses_validation_and_storage_payload_schemas():
    operation = planned_operation()
    plan = ExecutionPlan(
        eligibility=PlanEligibility.ELIGIBLE,
        validation_result=validation_result(),
        operations=[operation],
    )

    assert plan.operations[0].memory_id == operation.accepted_fact.fact.memory_id
    assert plan.operations[0].source_record.source_id == "S_NEW"
    assert plan.operations[0].accepted_fact.fact.source_id == "S_NEW"
    assert plan.operations[0].accepted_fact.embedding
    assert plan.operations[0].supersedes == ["M_OLD"]
    assert plan.validation_result.status == ValidationStatus.CLEAR


def test_planned_memory_operation_rejects_mismatched_memory_id():
    payload = planned_operation().model_dump()
    payload["memory_id"] = "M_OTHER"

    with pytest.raises(ValidationError, match="memory_id must match"):
        PlannedMemoryOperation.model_validate(payload)


def test_planned_memory_operation_rejects_mismatched_source_id():
    payload = planned_operation().model_dump()
    payload["source_record"]["source_id"] = "S_OTHER"

    with pytest.raises(ValidationError, match="source_record.source_id must match"):
        PlannedMemoryOperation.model_validate(payload)


def test_store_accepted_requires_embedding_vector():
    payload = planned_operation().model_dump()
    payload["accepted_fact"]["embedding"] = None

    with pytest.raises(ValidationError, match="requires an embedding vector"):
        PlannedMemoryOperation.model_validate(payload)


def test_execution_status_is_separate_from_plan_eligibility():
    plan = ExecutionPlan(
        eligibility=PlanEligibility.ELIGIBLE,
        validation_result=validation_result(),
        operations=[planned_operation()],
    )
    result = ExecutionResult(
        status=ExecutionStatus.PARTIAL,
        plan=plan,
        outcomes=[
            MemoryExecutionOutcome(
                memory_id="M_NEW",
                operation=plan.operations[0].operation,
                status=OperationExecutionStatus.FAILED,
                error="database unavailable",
            )
        ],
    )

    assert result.plan.operations[0].eligibility == PlanEligibility.ELIGIBLE
    assert result.outcomes[0].status == OperationExecutionStatus.FAILED
    assert result.status == ExecutionStatus.PARTIAL
