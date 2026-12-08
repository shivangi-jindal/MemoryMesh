from memorymesh.consistency_validation.schemas import ConsistencyValidationResult
from memorymesh.consistency_validation.schemas import ValidationStatus
from memorymesh.decision_engine.schemas import DecisionResult
from memorymesh.execution.execution_planner import ExecutionPlanner
from memorymesh.execution.memory_writer import MemoryWriter
from memorymesh.execution.schemas import ExecutionResult, ExecutionStatus
from memorymesh.schemas.memory import ExtractedFactWithEmbedding
from memorymesh.schemas.memory import ReviewItem, UncertainFactReview
from memorymesh.schemas.source import SourceRecord


class ExecutionPipeline:
    """Connect Step 4/5 results to the existing Step 6 planner and writer."""

    def __init__(self, writer: MemoryWriter):
        self.planner = ExecutionPlanner()
        self.writer = writer

    def execute(
        self,
        decision_result: DecisionResult,
        validation_result: ConsistencyValidationResult,
        accepted_fact: ExtractedFactWithEmbedding,
        source_record: SourceRecord,
    ) -> ExecutionResult:
        plan = self.planner.plan(
            decision_result,
            validation_result,
            accepted_fact=accepted_fact,
            source_record=source_record,
        )
        if validation_result.status != ValidationStatus.CLEAR:
            fact = accepted_fact.fact
            if (
                decision_result.incoming_fact != fact.model_dump(mode="json")
                or decision_result.incoming_memory_id != fact.memory_id
                or decision_result.incoming_source_id != source_record.source_id
                or fact.source_id != source_record.source_id
            ):
                return ExecutionResult(
                    status=ExecutionStatus.FAILED,
                    plan=plan,
                    review_error="Review persistence was refused because the fact/source does not match the Step 4 snapshot.",
                )
            explanations = [finding.explanation for finding in validation_result.findings]
            reason = "; ".join(explanations) or decision_result.reason
            review_item = ReviewItem(
                text=fact.text,
                reason=reason,
                source_id=source_record.source_id,
                fact_snapshot=fact,
            )
            try:
                review_id = self.writer.store_for_review(source_record, review_item)
            except Exception as exc:
                return ExecutionResult(
                    status=ExecutionStatus.FAILED,
                    plan=plan,
                    review_error=f"Could not persist required review record ({type(exc).__name__}): {exc}",
                )
            return ExecutionResult(
                status=ExecutionStatus.NEEDS_REVIEW,
                plan=plan,
                review_id=review_id,
            )
        return self.writer.execute(plan)

    def store_for_review(self, source_record: SourceRecord, review_item: ReviewItem) -> str:
        """Persist an uncertain fact snapshot outside confirmed-memory execution."""
        return self.writer.store_for_review(source_record, review_item)

    def list_pending_reviews(self) -> list[UncertainFactReview]:
        return self.writer.list_pending_reviews()
