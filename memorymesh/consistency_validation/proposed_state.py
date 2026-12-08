from collections import defaultdict
from copy import deepcopy

from memorymesh.consistency_validation.schemas import (
    ProposedActiveState,
    ProposedMemory,
    ProposedMemoryKind,
    ProposedMemoryStatus,
)
from memorymesh.decision_engine.schemas import DecisionAction


class ProposedStateBuilder:
    """Builds an immutable-by-convention snapshot; never edits input models."""

    SUPPORTED_ACTIONS = {
        DecisionAction.ADD,
        DecisionAction.RETAIN,
        DecisionAction.REPLACE,
        DecisionAction.HOLD,
    }

    def build(self, decision_result, retrieval_result, decisions_by_memory, _missing_decision_refs=()):
        existing_states = []
        replaced_ids = {
            decision.target_memory_id
            for decisions in decisions_by_memory.values()
            for decision in decisions
            if decision.action == DecisionAction.REPLACE and decision.target_memory_id
        }
        for candidate in retrieval_result.candidates:
            memory = candidate.memory
            decisions = decisions_by_memory.get(memory.memory_id, [])
            replaced = memory.memory_id in replaced_ids
            existing_states.append(ProposedMemory(
                kind=ProposedMemoryKind.EXISTING,
                status=ProposedMemoryStatus.REPLACED if replaced else ProposedMemoryStatus.ACTIVE,
                memory_id=memory.memory_id,
                existing_memory=memory.model_copy(deep=True),
                actions=[decision.action for decision in decisions if decision.action in self.SUPPORTED_ACTIONS],
            ))

        accepted_actions: list[DecisionAction] = []
        replacement_targets: list[str] = []
        has_hold = any(decision.action == DecisionAction.HOLD for decision in decision_result.decisions)
        if decision_result.action == DecisionAction.ADD and not decision_result.decisions:
            accepted_actions.append(DecisionAction.ADD)
        for decisions in decisions_by_memory.values():
            for decision in decisions:
                if decision.action in (DecisionAction.ADD, DecisionAction.REPLACE):
                    if decision.action not in accepted_actions:
                        accepted_actions.append(decision.action)
                    if decision.action == DecisionAction.REPLACE and decision.target_memory_id:
                        replacement_targets.append(decision.target_memory_id)

        incoming_states = []
        incoming_id = decision_result.incoming_memory_id
        if incoming_id and accepted_actions:
            incoming_states.append(ProposedMemory(
                kind=ProposedMemoryKind.INCOMING,
                status=(ProposedMemoryStatus.PROPOSED_AND_PENDING if has_hold
                        else ProposedMemoryStatus.PROPOSED),
                memory_id=incoming_id,
                incoming_fact=deepcopy(decision_result.incoming_fact),
                actions=accepted_actions,
                replacement_targets=list(dict.fromkeys(replacement_targets)),
            ))
        elif incoming_id and has_hold:
            incoming_states.append(ProposedMemory(
                kind=ProposedMemoryKind.INCOMING,
                status=ProposedMemoryStatus.PENDING_REVIEW,
                memory_id=incoming_id,
                incoming_fact=deepcopy(decision_result.incoming_fact),
                actions=[DecisionAction.HOLD],
            ))

        # A missing decision reference has no retrieval snapshot, but is retained
        # in the result as a finding rather than fabricating a memory record.
        return ProposedActiveState(existing_memories=existing_states, incoming_memories=incoming_states)
