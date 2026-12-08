from memorymesh.consistency_validation.consistency_validator import ConsistencyValidator
from memorymesh.consistency_validation.proposed_state import ProposedStateBuilder
from memorymesh.consistency_validation.schemas import (
    ConsistencyValidationResult,
    FindingType,
    ValidationStatus,
)


class ConsistencyValidationPipeline:
    """Validates a Step 4 proposal against its original Step 2 candidate set."""

    def __init__(self):
        self.validator = ConsistencyValidator()
        self.state_builder = ProposedStateBuilder()

    def validate(self, decision_result, retrieval_result) -> ConsistencyValidationResult:
        findings, decisions_by_memory, missing_refs = self.validator.validate(decision_result, retrieval_result)
        proposed_state = self.state_builder.build(
            decision_result, retrieval_result, decisions_by_memory, missing_refs
        )
        if any(item.finding_type in (
            FindingType.ACTIVE_CONTRADICTION,
            FindingType.CONFLICTING_ACTION_PLAN,
        ) for item in findings):
            status = ValidationStatus.INCONSISTENT
        elif findings:
            status = ValidationStatus.NEEDS_REVIEW
        else:
            status = ValidationStatus.CLEAR
        return ConsistencyValidationResult(
            status=status,
            proposed_state=proposed_state,
            findings=findings,
            decision_result=decision_result.model_copy(deep=True),
        )
