from memorymesh.database.memory_repository import InvalidMemoryIntervalError, PostgresMemoryRepository
from memorymesh.consistency_validation.schemas import ValidationStatus
from memorymesh.execution.schemas import (
    ExecutionPlan,
    ExecutionResult,
    ExecutionStatus,
    MemoryExecutionOutcome,
    OperationExecutionStatus,
    PlanEligibility,
    PlannedOperationType,
)
from memorymesh.schemas.memory import ReviewItem, UncertainFactReview
from memorymesh.schemas.source import SourceRecord


class MemoryWriter:
    """Execute eligible plan operations through the existing repository."""

    def __init__(self, repository: PostgresMemoryRepository):
        self.repository = repository

    def execute(self, plan: ExecutionPlan) -> ExecutionResult:
        outcomes: list[MemoryExecutionOutcome] = []
        plan_is_eligible = (
            plan.eligibility == PlanEligibility.ELIGIBLE
            and plan.validation_result.status == ValidationStatus.CLEAR
        )

        for operation in plan.operations:
            if not plan_is_eligible or operation.eligibility != PlanEligibility.ELIGIBLE:
                outcomes.append(MemoryExecutionOutcome(
                    memory_id=operation.memory_id,
                    operation=operation.operation,
                    status=OperationExecutionStatus.SKIPPED,
                ))
                continue

            try:
                if operation.supersedes:
                    self.repository.store_accepted(
                        operation.source_record,
                        operation.accepted_fact,
                        supersedes=operation.supersedes,
                    )
                else:
                    self.repository.store_accepted(
                        operation.source_record,
                        operation.accepted_fact,
                    )
            except InvalidMemoryIntervalError as exc:
                review_item = ReviewItem(
                    text=operation.accepted_fact.fact.text,
                    reason=str(exc),
                    source_id=operation.source_record.source_id,
                    fact_snapshot=operation.accepted_fact.fact,
                )
                try:
                    review_id = self.repository.store_for_review(operation.source_record, review_item)
                except Exception as review_exc:
                    outcomes.append(MemoryExecutionOutcome(
                        memory_id=operation.memory_id,
                        operation=operation.operation,
                        status=OperationExecutionStatus.FAILED,
                        error=(
                            f"Memory write requires review ({exc}), but review persistence failed "
                            f"({type(review_exc).__name__}): {review_exc}"
                        ),
                    ))
                else:
                    outcomes.append(MemoryExecutionOutcome(
                        memory_id=operation.memory_id,
                        operation=operation.operation,
                        status=OperationExecutionStatus.REVIEW_REQUIRED,
                        error=str(exc),
                        review_id=review_id,
                    ))
            except Exception as exc:
                outcomes.append(MemoryExecutionOutcome(
                    memory_id=operation.memory_id,
                    operation=operation.operation,
                    status=OperationExecutionStatus.FAILED,
                    error=str(exc),
                ))
            else:
                outcomes.append(MemoryExecutionOutcome(
                    memory_id=operation.memory_id,
                    operation=operation.operation,
                    status=OperationExecutionStatus.SUCCEEDED,
                ))

        for attachment in plan.source_attachments:
            if not plan_is_eligible or attachment.eligibility != PlanEligibility.ELIGIBLE:
                outcomes.append(MemoryExecutionOutcome(
                    memory_id=attachment.memory_id,
                    operation=PlannedOperationType.ATTACH_SOURCE,
                    status=OperationExecutionStatus.SKIPPED,
                ))
                continue
            try:
                self.repository.attach_source(attachment.memory_id, attachment.source_record)
            except Exception as exc:
                outcomes.append(MemoryExecutionOutcome(
                    memory_id=attachment.memory_id,
                    operation=PlannedOperationType.ATTACH_SOURCE,
                    status=OperationExecutionStatus.FAILED,
                    error=str(exc),
                ))
            else:
                outcomes.append(MemoryExecutionOutcome(
                    memory_id=attachment.memory_id,
                    operation=PlannedOperationType.ATTACH_SOURCE,
                    status=OperationExecutionStatus.SUCCEEDED,
                ))

        return ExecutionResult(
            status=self._aggregate_status(outcomes),
            plan=plan,
            outcomes=outcomes,
        )

    def store_for_review(self, source: SourceRecord, review_item: ReviewItem) -> str:
        return self.repository.store_for_review(source, review_item)

    def list_pending_reviews(self) -> list[UncertainFactReview]:
        return self.repository.list_pending_reviews()

    @staticmethod
    def _aggregate_status(outcomes: list[MemoryExecutionOutcome]) -> ExecutionStatus:
        if not outcomes or all(item.status == OperationExecutionStatus.SKIPPED for item in outcomes):
            return ExecutionStatus.NOT_STARTED
        if any(item.status == OperationExecutionStatus.REVIEW_REQUIRED for item in outcomes):
            return ExecutionStatus.NEEDS_REVIEW
        succeeded = sum(item.status == OperationExecutionStatus.SUCCEEDED for item in outcomes)
        failed = sum(item.status == OperationExecutionStatus.FAILED for item in outcomes)
        if succeeded == len(outcomes):
            return ExecutionStatus.COMPLETED
        if failed == len(outcomes):
            return ExecutionStatus.FAILED
        return ExecutionStatus.PARTIAL
