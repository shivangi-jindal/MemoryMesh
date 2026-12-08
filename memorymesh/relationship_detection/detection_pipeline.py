from memorymesh.relationship_detection.context_matcher import ContextMatcher
from memorymesh.relationship_detection.entity_matcher import EntityMatcher
from memorymesh.relationship_detection.normalizer import FactNormalizer
from memorymesh.relationship_detection.relationship_classifier import RelationshipClassifier
from memorymesh.relationship_detection.schemas import (
    CheckResult,
    Comparison,
    ComparisonChecks,
    DetectionResult,
    ExistingSourceProvenance,
)
from memorymesh.relationship_detection.temporal_checker import TemporalChecker
from memorymesh.relationship_detection.value_comparator import ValueComparator
from memorymesh.schemas.memory import FactCertainty


class DetectionPipeline:
    """Compare one Step 1 fact with every ranked Step 2 candidate."""

    def __init__(self):
        normalizer = FactNormalizer()
        self.entity_matcher = EntityMatcher(normalizer)
        self.context_matcher = ContextMatcher()
        self.value_comparator = ValueComparator(normalizer)
        self.temporal_checker = TemporalChecker()
        self.classifier = RelationshipClassifier()

    @staticmethod
    def _fact(incoming):
        if hasattr(incoming, "fact"):
            return incoming.fact
        return incoming

    def compare(self, incoming, retrieval_result) -> DetectionResult:
        fact = self._fact(incoming)
        if fact.certainty != FactCertainty.CONFIRMED:
            return DetectionResult(
                new_memory_id=fact.memory_id,
                new_source_id=fact.source_id,
                comparisons=[],
            )
        comparisons = []
        # Do not slice by top_k; consume all candidates Step 2 returned.
        for candidate in retrieval_result.candidates:
            existing = candidate.memory
            entity = self.entity_matcher.compare(fact.subject, existing.subject)
            if entity == CheckResult.MATCH:
                incoming_attribute = FactNormalizer.attribute(fact.attribute)
                existing_attribute = FactNormalizer.attribute(existing.attribute)
                attribute = CheckResult.MATCH if incoming_attribute == existing_attribute else CheckResult.DIFFERENT
            elif fact.attribute and existing.attribute:
                incoming_attribute = FactNormalizer.attribute(fact.attribute)
                existing_attribute = FactNormalizer.attribute(existing.attribute)
                attribute = CheckResult.MATCH if incoming_attribute == existing_attribute else CheckResult.DIFFERENT
            else:
                attribute = CheckResult.UNKNOWN

            context = self.context_matcher.compare(fact.context, existing.context)
            value = self.value_comparator.compare(fact.attribute, fact.value, existing.value)
            temporal = self.temporal_checker.compare(
                fact.valid_from, fact.valid_until, existing.valid_from, existing.valid_until
            )
            checks = ComparisonChecks(
                entity=entity,
                attribute=attribute,
                context=context,
                value=value,
                temporal=temporal,
            )
            relationship, reason = self.classifier.classify(checks)
            comparisons.append(Comparison(
                existing_memory_id=existing.memory_id,
                existing_source_id=existing.source_id,
                existing_source=ExistingSourceProvenance(
                    source_type=existing.source_type,
                    source_ref=existing.source_ref,
                    trust_score=existing.trust_score,
                    event_date=existing.event_date.isoformat(),
                    received_at=existing.received_at.isoformat(),
                ),
                relationship=relationship,
                checks=checks,
                reason=reason,
            ))
        return DetectionResult(
            new_memory_id=fact.memory_id,
            new_source_id=fact.source_id,
            comparisons=comparisons,
        )
