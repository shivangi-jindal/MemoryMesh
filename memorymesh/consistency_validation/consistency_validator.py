from collections import defaultdict
import math

from memorymesh.consistency_validation.schemas import (
    FindingType,
    ValidationFinding,
)
from memorymesh.decision_engine.schemas import DecisionAction
from memorymesh.relationship_detection.schemas import Relationship


class ConsistencyValidator:
    """Checks Step 4 coverage and policy compatibility without re-running Step 4."""

    SUPPORTED_ACTIONS = {
        DecisionAction.ADD,
        DecisionAction.RETAIN,
        DecisionAction.REPLACE,
        DecisionAction.HOLD,
    }

    @staticmethod
    def _replacement_is_supported(decision) -> bool:
        incoming = decision.incoming_score
        existing = decision.existing_score
        timestamps = decision.timestamp_comparison
        if incoming is None or existing is None or timestamps is None:
            return False
        if incoming.status.value != "available" or existing.status.value != "available":
            return False
        if incoming.score is None or existing.score is None:
            return False
        if not math.isfinite(incoming.score) or not math.isfinite(existing.score):
            return False
        if timestamps.incoming_timestamp is None or timestamps.existing_timestamp is None:
            return False
        return (
            timestamps.incoming_is_newer is True
            and timestamps.incoming_timestamp > timestamps.existing_timestamp
            and incoming.score > existing.score
        )

    @classmethod
    def _action_matches_step4_policy(cls, decision, *, canonical_retained: bool = False) -> bool:
        relationship = decision.relationship
        action = decision.action
        if relationship == Relationship.CONSISTENT:
            return (
                action == DecisionAction.RETAIN
                and decision.target_memory_id == decision.existing_memory_id
                and decision.status.value == "ACCEPTED"
            )
        if relationship in (Relationship.RELATED, Relationship.UNRELATED):
            if (
                relationship == Relationship.UNRELATED
                and canonical_retained
                and action == DecisionAction.RETAIN
                and decision.target_memory_id is None
                and decision.source_to_attach is None
                and decision.status.value == "ACCEPTED"
            ):
                return True
            return (
                action == DecisionAction.ADD
                and decision.target_memory_id is None
                and decision.status.value == "ACCEPTED"
            )
        if relationship == Relationship.UNCERTAIN:
            return (
                action == DecisionAction.HOLD
                and decision.target_memory_id is None
                and decision.status.value == "REVIEW"
            )
        if relationship == Relationship.CONTRADICTION:
            replace_supported = cls._replacement_is_supported(decision)
            if action == DecisionAction.REPLACE:
                return (
                    decision.target_memory_id == decision.existing_memory_id
                    and decision.status.value == "ACCEPTED"
                    and replace_supported
                )
            if action == DecisionAction.HOLD:
                return (
                    decision.target_memory_id is None
                    and decision.status.value == "REVIEW"
                    and not replace_supported
                )
        return False

    def validate(self, decision_result, retrieval_result):
        findings: list[ValidationFinding] = []
        memory_by_id = {candidate.memory.memory_id: candidate.memory for candidate in retrieval_result.candidates}
        decisions_by_memory: dict[str, list] = defaultdict(list)
        decision_counts: dict[str, int] = defaultdict(int)
        for decision in decision_result.decisions:
            decision_counts[decision.existing_memory_id] += 1

        for candidate in retrieval_result.candidates:
            memory_id = candidate.memory.memory_id
            count = decision_counts.get(memory_id, 0)
            if count == 0:
                findings.append(ValidationFinding(
                    finding_type=FindingType.MISSING_DECISION,
                    incoming_memory_id=decision_result.incoming_memory_id,
                    affected_memory_ids=[memory_id],
                    explanation="A retrieved candidate has no corresponding Step 4 decision.",
                ))
            elif count > 1:
                findings.append(ValidationFinding(
                    finding_type=FindingType.DUPLICATE_DECISION,
                    incoming_memory_id=decision_result.incoming_memory_id,
                    affected_memory_ids=[memory_id],
                    related_actions=[
                        item.action for item in decision_result.decisions
                        if item.existing_memory_id == memory_id
                    ],
                    explanation="A retrieved candidate has multiple Step 4 decisions; the candidate is not eligible for planning.",
                ))
        duplicate_ids = {memory_id for memory_id, count in decision_counts.items() if count > 1}

        canonical_retained = any(
            decision.relationship == Relationship.CONSISTENT
            and decision.action == DecisionAction.RETAIN
            and decision.target_memory_id == decision.existing_memory_id
            and decision.status.value == "ACCEPTED"
            and (memory := memory_by_id.get(decision.existing_memory_id)) is not None
            and memory.source_id == decision.existing_source_id
            for decision in decision_result.decisions
        )

        if decision_result.action is not None and (
            decision_result.action not in self.SUPPORTED_ACTIONS
            or decision_result.action != DecisionAction.ADD
            or decision_result.decisions
        ):
            findings.append(ValidationFinding(
                finding_type=FindingType.UNSUPPORTED_ACTION,
                incoming_memory_id=decision_result.incoming_memory_id,
                related_actions=[decision_result.action],
                explanation=f"Top-level Step 4 action {decision_result.action.value} is unsupported by Step 5.",
            ))
        elif (
            decision_result.action == DecisionAction.ADD
            and decision_result.status.value != "ACCEPTED"
        ):
            findings.append(ValidationFinding(
                finding_type=FindingType.INCOMPATIBLE_ACTION,
                incoming_memory_id=decision_result.incoming_memory_id,
                related_actions=[DecisionAction.ADD],
                explanation=(
                    "A top-level ADD is executable only when Step 4 marks the incoming fact ACCEPTED."
                ),
            ))

        for decision in decision_result.decisions:
            memory = memory_by_id.get(decision.existing_memory_id)
            reference_valid = memory is not None and memory.source_id == decision.existing_source_id
            if memory is None:
                findings.append(ValidationFinding(
                    finding_type=FindingType.MISSING_REFERENCE,
                    incoming_memory_id=decision_result.incoming_memory_id,
                    affected_memory_ids=[decision.existing_memory_id],
                    related_actions=[decision.action],
                    relationships=[decision.relationship],
                    explanation="Step 4 decision references an existing memory absent from the supplied Step 2 result.",
                ))
            elif memory.source_id != decision.existing_source_id:
                findings.append(ValidationFinding(
                    finding_type=FindingType.MISSING_REFERENCE,
                    incoming_memory_id=decision_result.incoming_memory_id,
                    affected_memory_ids=[decision.existing_memory_id],
                    related_actions=[decision.action],
                    relationships=[decision.relationship],
                    explanation="Step 4 decision source reference does not match the retrieved memory's source_id.",
                ))
            if decision.action not in self.SUPPORTED_ACTIONS:
                findings.append(ValidationFinding(
                    finding_type=FindingType.UNSUPPORTED_ACTION,
                    incoming_memory_id=decision_result.incoming_memory_id,
                    affected_memory_ids=[decision.existing_memory_id],
                    related_actions=[decision.action],
                    relationships=[decision.relationship],
                    explanation=f"Step 4 action {decision.action.value} is unsupported by Step 5; no new action is inferred.",
                ))
                continue

            if decision.action == DecisionAction.REPLACE and (
                decision.target_memory_id is None
                or decision.target_memory_id != decision.existing_memory_id
                or decision.target_memory_id not in memory_by_id
            ):
                findings.append(ValidationFinding(
                    finding_type=FindingType.MISSING_REFERENCE,
                    incoming_memory_id=decision_result.incoming_memory_id,
                    affected_memory_ids=[decision.target_memory_id] if decision.target_memory_id else [],
                    related_actions=[decision.action],
                    relationships=[decision.relationship],
                    explanation="REPLACE target_memory_id must be the exact retrieved candidate being replaced.",
                ))
                continue

            if decision.existing_memory_id in duplicate_ids:
                continue

            if reference_valid and not self._action_matches_step4_policy(
                decision, canonical_retained=canonical_retained
            ):
                findings.append(ValidationFinding(
                    finding_type=FindingType.INCOMPATIBLE_ACTION,
                    incoming_memory_id=decision_result.incoming_memory_id,
                    affected_memory_ids=[decision.existing_memory_id],
                    related_actions=[decision.action],
                    relationships=[decision.relationship],
                    explanation=(
                        f"Step 4 action {decision.action.value} or its supporting evidence is incompatible "
                        f"with relationship {decision.relationship.value} under the established decision policy."
                    ),
                ))
                continue

            if reference_valid:
                decisions_by_memory[decision.existing_memory_id].append(decision)

            if reference_valid and decision.action == DecisionAction.HOLD:
                findings.append(ValidationFinding(
                    finding_type=FindingType.REVIEW_REQUIRED,
                    incoming_memory_id=decision_result.incoming_memory_id,
                    affected_memory_ids=[decision.existing_memory_id],
                    related_actions=[decision.action],
                    relationships=[decision.relationship],
                    explanation="Step 4 held this candidate; review is required. HOLD alone is not treated as an inconsistency.",
                ))

        validated_decisions = [decision for group in decisions_by_memory.values() for decision in group]
        accepted_incoming = any(
            decision.action in (DecisionAction.ADD, DecisionAction.REPLACE)
            for decision in validated_decisions
        ) or (decision_result.action == DecisionAction.ADD and not decision_result.decisions)
        if accepted_incoming and not decision_result.incoming_memory_id:
            findings.append(ValidationFinding(
                finding_type=FindingType.MISSING_REFERENCE,
                incoming_memory_id=None,
                explanation="Step 4 proposes an incoming memory action but provides no incoming_memory_id.",
            ))
        has_retain = any(decision.action == DecisionAction.RETAIN for decision in validated_decisions)
        has_add = any(decision.action == DecisionAction.ADD for decision in validated_decisions) or (
            decision_result.action == DecisionAction.ADD and not decision_result.decisions
        )
        if has_retain and has_add:
            retain_ids = [d.existing_memory_id for d in validated_decisions if d.action == DecisionAction.RETAIN]
            add_ids = [d.existing_memory_id for d in validated_decisions if d.action == DecisionAction.ADD]
            findings.append(ValidationFinding(
                finding_type=FindingType.CONFLICTING_ACTION_PLAN,
                incoming_memory_id=decision_result.incoming_memory_id,
                affected_memory_ids=list(dict.fromkeys(retain_ids + add_ids)),
                related_actions=[DecisionAction.RETAIN, DecisionAction.ADD],
                explanation="The same incoming fact is both retained under an existing canonical memory and proposed as a separate ADD.",
            ))

        # A proposed incoming fact cannot coexist with a contradictory memory
        # that remains active because its candidate action is HOLD or otherwise
        # fails to remove that memory from the proposed state.
        if accepted_incoming:
            for decision in decision_result.decisions:
                if decision.relationship != Relationship.CONTRADICTION:
                    continue
                memory = memory_by_id.get(decision.existing_memory_id)
                if memory is None or memory.source_id != decision.existing_source_id:
                    continue
                removed = (
                    decision.action == DecisionAction.REPLACE
                    and decision.target_memory_id == decision.existing_memory_id
                    and decision.existing_memory_id in memory_by_id
                )
                if removed:
                    continue
                findings.append(ValidationFinding(
                    finding_type=FindingType.ACTIVE_CONTRADICTION,
                    incoming_memory_id=decision_result.incoming_memory_id,
                    affected_memory_ids=[decision.existing_memory_id],
                    related_actions=[decision.action],
                    relationships=[decision.relationship],
                    explanation=(
                        "The incoming fact is proposed through ADD/REPLACE, while this known contradictory "
                        "memory remains active in the proposed state."
                    ),
                ))

        return findings, dict(decisions_by_memory), []
