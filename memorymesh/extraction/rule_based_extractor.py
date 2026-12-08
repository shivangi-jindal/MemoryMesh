from datetime import datetime

from memorymesh.extraction.attribute_extractor import AttributeExtractor
from memorymesh.extraction.context_extractor import ContextExtractor
from memorymesh.extraction.embedding_generator import EmbeddingGenerator
from memorymesh.extraction.entity_extractor import EntityExtractor
from memorymesh.extraction.nlp_processor import NlpProcessor
from memorymesh.extraction.normalizer import Normalizer
from memorymesh.extraction.relationship_claim_extractor import RelationshipClaimExtractor
from memorymesh.extraction.temporal_extractor import TemporalExtractor
from memorymesh.extraction.uncertainty_detector import UncertaintyDetector
from memorymesh.extraction.validator import FactValidator
from memorymesh.schemas.memory import (
    ExtractedFact,
    ExtractedFactWithEmbedding,
    ExtractionResult,
    FactCertainty,
    ReviewItem,
)
from memorymesh.schemas.source import SourceRecord


class RuleBasedFactExtractor:
    """Existing deterministic extraction flow, retained as a complete fallback."""

    def __init__(
        self,
        known_entities: dict[str, list[str]] | None = None,
        embedding_generator: EmbeddingGenerator | None = None,
        nlp: NlpProcessor | None = None,
    ):
        names = list(known_entities or {})
        self.nlp = nlp or NlpProcessor(known_entities=names)
        self.entities = EntityExtractor(known_entities)
        self.relationships = RelationshipClaimExtractor(self.entities)
        self.attributes = AttributeExtractor()
        self.context = ContextExtractor()
        self.temporal = TemporalExtractor()
        self.uncertainty = UncertaintyDetector()
        self.normalizer = Normalizer()
        self.validator = FactValidator()
        self.embedding_generator = embedding_generator

    def extract(self, text: str, source: SourceRecord) -> ExtractionResult:
        result = ExtractionResult()
        for sentence in self.nlp.process(text):
            certainty = (
                FactCertainty.UNCERTAIN
                if self.uncertainty.is_uncertain(sentence.text)
                else FactCertainty.CONFIRMED
            )
            relation, relation_review_reason = self.relationships.extract(
                sentence.text,
                getattr(sentence, "doc", None),
                source.received_at,
            )
            if relation is not None:
                if (
                    relation_review_reason
                    or relation.certainty == FactCertainty.UNCERTAIN
                    or relation.valid_from is None
                ):
                    if relation_review_reason:
                        reason = relation_review_reason
                    elif relation.certainty == FactCertainty.UNCERTAIN:
                        reason = "The extracted relationship is uncertain and requires review before it can be treated as confirmed."
                    else:
                        reason = "The relationship validity start is unknown and requires review before active storage."
                    result.review_items.append(ReviewItem(
                        text=sentence.text,
                        reason=reason,
                        source_id=source.source_id,
                        relationship_snapshot=relation,
                    ))
                else:
                    result.relationships.append(relation)
            if relation_review_reason and relation is None:
                result.review_items.append(ReviewItem(
                    text=sentence.text,
                    reason=relation_review_reason,
                    source_id=source.source_id,
                ))

            entity = self.entities.extract(sentence.text)
            attributes = self.attributes.extract(sentence.text)
            if not entity or not attributes:
                if relation is None and relation_review_reason is None:
                    result.review_items.append(ReviewItem(
                        text=sentence.text,
                        reason="Could not identify one supported DevOps entity and attribute-value pair.",
                        source_id=source.source_id,
                    ))
                continue
            for extracted in attributes:
                fact = ExtractedFact(
                    text=sentence.text,
                    subject=entity,
                    attribute=extracted.attribute,
                    value=self.normalizer.normalize(extracted.value),
                    context=self.context.extract(sentence.text),
                    valid_from=self.temporal.extract_valid_from(
                        sentence.text,
                        source.received_at,
                        fallback_to_reference=certainty == FactCertainty.CONFIRMED,
                    ),
                    valid_until=self.temporal.extract_valid_until(sentence.text, source.received_at),
                    certainty=certainty,
                    created_at=source.received_at,
                    expired_at=None,
                    source_id=source.source_id,
                )
                if fact.certainty == FactCertainty.UNCERTAIN:
                    result.review_items.append(ReviewItem(
                        text=sentence.text,
                        reason="The extracted proposition is uncertain and requires review before it can become an active memory.",
                        source_id=source.source_id,
                        fact_snapshot=fact,
                    ))
                    continue
                if fact.valid_from is not None and fact.valid_until is not None:
                    start = datetime.fromisoformat(fact.valid_from)
                    end = datetime.fromisoformat(fact.valid_until)
                    if end < start:
                        result.review_items.append(ReviewItem(
                            text=sentence.text,
                            reason=(
                                "The extracted validity end precedes its start. "
                                "The interval was saved for review without creating an active fact."
                            ),
                            source_id=source.source_id,
                            fact_snapshot=fact,
                        ))
                        continue
                if fact.valid_from is None:
                    result.review_items.append(ReviewItem(
                        text=sentence.text,
                        reason=(
                            "Validity start is unknown. The fact was saved for review "
                            "without inferring a start date."
                        ),
                        source_id=source.source_id,
                        fact_snapshot=fact,
                    ))
                    continue
                review = self.validator.validate(fact)
                if review:
                    result.review_items.append(review.model_copy(update={"fact_snapshot": fact}))
                    continue
                embedding = self.embedding_generator.generate(fact.text) if self.embedding_generator else None
                result.facts.append(ExtractedFactWithEmbedding(
                    fact=fact,
                    embedding=embedding,
                ))
        return result
