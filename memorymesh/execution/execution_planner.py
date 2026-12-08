from memorymesh.consistency_validation.schemas import ConsistencyValidationResult, ValidationStatus
from memorymesh.decision_engine.schemas import DecisionAction, DecisionResult, SourceEvidence
from memorymesh.execution.schemas import (
    ExecutionPlan,
    PlanEligibility,
    PlannedMemoryOperation,
    PlannedSourceAttachment,
)
from memorymesh.schemas.memory import ExtractedFactWithEmbedding
from memorymesh.schemas.memory import FactCertainty
from memorymesh.schemas.source import SourceRecord


class ExecutionPlanner:
    """Translate a Step 4 proposal and Step 5 verdict into storage operations."""

    _ELIGIBILITY_BY_VALIDATION = {
        ValidationStatus.CLEAR: PlanEligibility.ELIGIBLE,
        ValidationStatus.NEEDS_REVIEW: PlanEligibility.NEEDS_REVIEW,
        ValidationStatus.INCONSISTENT: PlanEligibility.BLOCKED,
    }

    def plan(
        self,
        decision_result: DecisionResult,
        validation_result: ConsistencyValidationResult,
        *,
        accepted_fact: ExtractedFactWithEmbedding | None = None,
        source_record: SourceRecord | None = None,
    ) -> ExecutionPlan:
        """Build a deterministic plan; this method never persists data.

        Step 4 does not carry the embedding, so ADD/REPLACE plans require the
        Step 1 accepted fact and its source record as additional inputs.
        """
        if decision_result.model_dump(mode="json") != validation_result.decision_result.model_dump(mode="json"):
            raise ValueError("Step 4 decision result does not match the result validated by Step 5")

        eligibility = self._ELIGIBILITY_BY_VALIDATION[validation_result.status]
        if validation_result.status != ValidationStatus.CLEAR:
            return ExecutionPlan(
                eligibility=eligibility,
                validation_result=validation_result,
                operations=[],
            )

        decisions = decision_result.decisions
        store_decisions = []
        source_attachments = []
        if decisions:
            store_decisions = [
                decision for decision in decisions
                if decision.action in (DecisionAction.ADD, DecisionAction.REPLACE)
            ]
            all_retain_decisions = [
                decision for decision in decisions
                if decision.action == DecisionAction.RETAIN
            ]
            canonical_retain_exists = any(
                decision.relationship.value == "CONSISTENT"
                and decision.target_memory_id == decision.existing_memory_id
                and decision.source_to_attach is not None
                for decision in all_retain_decisions
            )
            retain_decisions = []
            has_hold = any(decision.action == DecisionAction.HOLD for decision in decisions)
            # A held incoming fact is not stored as active, even if malformed
            # upstream input claims CLEAR. The Step 5 result itself is retained.
            if has_hold:
                store_decisions = []
                retain_decisions = []
            supersedes = list(dict.fromkeys(
                decision.target_memory_id
                for decision in store_decisions
                if decision.action == DecisionAction.REPLACE and decision.target_memory_id
            ))
            reasons = [
                f"{decision.action.value} for {decision.existing_memory_id}: {decision.reason}"
                for decision in store_decisions
            ]
            for decision in ([] if has_hold else all_retain_decisions):
                if decision.source_to_attach is None:
                    if (
                        decision.relationship.value == "UNRELATED"
                        and decision.target_memory_id is None
                        and canonical_retain_exists
                    ):
                        continue
                    raise ValueError("RETAIN without source evidence is valid only for a suppressed unrelated candidate")
                if decision.target_memory_id != decision.existing_memory_id:
                    raise ValueError("RETAIN must target its exact existing memory")
                retain_decisions.append(decision)
                if decision.source_to_attach is None:
                    raise ValueError("RETAIN requires source evidence to preserve supporting provenance")
                source_attachments.append((decision, decision.source_to_attach))
            if not store_decisions and not retain_decisions:
                return ExecutionPlan(
                    eligibility=eligibility,
                    validation_result=validation_result,
                    operations=[],
                )
        elif decision_result.action == DecisionAction.ADD:
            supersedes = []
            reasons = [decision_result.reason]
        else:
            # HOLD does not produce persistence operations.
            return ExecutionPlan(
                eligibility=eligibility,
                validation_result=validation_result,
                operations=[],
            )

        if accepted_fact is None or source_record is None:
            raise ValueError("Planning requires the Step 1 fact and its source record")
        self._validate_incoming_snapshot(decision_result, accepted_fact, source_record)

        planned_attachments = []
        for decision, source_evidence in source_attachments:
            if source_evidence.model_dump(mode="json") != decision_result.incoming_source.model_dump(mode="json"):
                raise ValueError("RETAIN source evidence does not match the incoming source record")
            planned_attachments.append(PlannedSourceAttachment(
                memory_id=decision.existing_memory_id,
                eligibility=PlanEligibility.ELIGIBLE,
                source_record=source_record,
                source_evidence=source_evidence,
                reason=decision.reason,
            ))

        operations = []
        if store_decisions or (not decisions and decision_result.action == DecisionAction.ADD):
            if accepted_fact.fact.certainty != FactCertainty.CONFIRMED:
                raise ValueError("Uncertain facts cannot be planned as confirmed memory writes")
            operation = PlannedMemoryOperation(
                memory_id=accepted_fact.fact.memory_id,
                eligibility=PlanEligibility.ELIGIBLE,
                source_record=source_record,
                accepted_fact=accepted_fact,
                supersedes=supersedes,
                reason="; ".join(reasons),
            )
            operations.append(operation)

        return ExecutionPlan(
            eligibility=eligibility,
            validation_result=validation_result,
            operations=operations,
            source_attachments=planned_attachments,
        )

    @staticmethod
    def _validate_incoming_snapshot(decision_result, accepted_fact, source_record):
        if accepted_fact.fact.certainty != FactCertainty.CONFIRMED:
            if decision_result.action == DecisionAction.ADD or any(
                item.action in (DecisionAction.ADD, DecisionAction.REPLACE)
                for item in decision_result.decisions
            ):
                raise ValueError("Uncertain facts cannot be planned as confirmed memory writes")
        accepted_fact_snapshot = accepted_fact.fact.model_dump(mode="json")
        if decision_result.incoming_fact != accepted_fact_snapshot:
            raise ValueError(
                "Step 1 accepted fact does not match the complete incoming fact snapshot validated by Step 5"
            )
        if decision_result.incoming_memory_id != accepted_fact.fact.memory_id:
            raise ValueError("Step 1 fact memory_id does not match the Step 4 incoming memory_id")
        if decision_result.incoming_source_id != source_record.source_id:
            raise ValueError("SourceRecord.source_id does not match the Step 4 incoming source_id")
        expected_source = SourceEvidence(
            source_id=source_record.source_id,
            source_type=source_record.source_type,
            source_ref=source_record.source_ref,
            trust_score=source_record.trust_score,
            event_date=str(source_record.event_date),
            received_at=source_record.received_at,
        )
        if decision_result.incoming_source.model_dump(mode="json") != expected_source.model_dump(mode="json"):
            raise ValueError("Step 4 incoming source evidence does not match the supplied SourceRecord")
