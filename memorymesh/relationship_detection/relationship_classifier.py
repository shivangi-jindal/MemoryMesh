from memorymesh.relationship_detection.schemas import CheckResult, ComparisonChecks, Relationship


class RelationshipClassifier:
    """Applies conservative relationship rules to already-computed checks."""

    @staticmethod
    def classify(checks: ComparisonChecks) -> tuple[Relationship, str]:
        if checks.entity == CheckResult.DIFFERENT:
            return Relationship.UNRELATED, "The facts refer to explicitly different entities."

        if checks.entity == CheckResult.MATCH and checks.attribute == CheckResult.DIFFERENT:
            return Relationship.RELATED, "The facts concern the same entity but different attributes."

        if checks.entity != CheckResult.MATCH or checks.attribute != CheckResult.MATCH:
            return Relationship.UNCERTAIN, "Entity or attribute equivalence is not established."

        if checks.value == CheckResult.EQUAL:
            if checks.context == CheckResult.DIFFERENT:
                return Relationship.RELATED, "The values agree, but the facts apply to explicitly different contexts."
            return Relationship.CONSISTENT, "The same entity and attribute have equal normalized values in compatible known contexts."

        if checks.value == CheckResult.COMPATIBLE:
            if checks.context == CheckResult.DIFFERENT:
                return Relationship.RELATED, "The values are compatible, but the facts apply to explicitly different contexts."
            return Relationship.CONSISTENT, "The values are demonstrably compatible in contexts that do not conflict."

        if checks.value == CheckResult.INCOMPATIBLE:
            if checks.context == CheckResult.DIFFERENT:
                return Relationship.RELATED, "The incompatible values apply to explicitly different contexts."
            if checks.context != CheckResult.MATCH:
                return Relationship.UNCERTAIN, "The values differ, but matching context is not established."
            if checks.temporal == CheckResult.OVERLAP:
                return Relationship.CONTRADICTION, "Same entity, attribute, and context have incompatible values during overlapping validity periods."
            if checks.temporal == CheckResult.NON_OVERLAP:
                return Relationship.RELATED, "The same property has incompatible values during known non-overlapping validity periods."
            return Relationship.UNCERTAIN, "The values conflict, but temporal overlap cannot be established."

        return Relationship.UNCERTAIN, "The available values or comparison evidence are insufficient for a safe classification."
