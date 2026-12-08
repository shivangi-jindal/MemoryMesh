from datetime import date, datetime, time, timezone
import logging
import os
import re

from memorymesh.extraction.embedding_generator import EmbeddingGenerator
from memorymesh.extraction.attribute_extractor import AttributeExtractor
from memorymesh.extraction.context_extractor import ContextExtractor
from memorymesh.extraction.nlp_processor import NlpProcessor
from memorymesh.extraction.normalizer import Normalizer
from memorymesh.extraction.rule_based_extractor import RuleBasedFactExtractor
from memorymesh.extraction.uncertainty_detector import UncertaintyDetector
from memorymesh.extraction.validator import FactValidator
from memorymesh.extraction.llm_fact_extractor import LLMFactExtractor
from memorymesh.extraction.llm_extraction_schema import LLMExtractionBatch
from memorymesh.extraction.llm_fact_schema import LLMFact
from memorymesh.schemas.memory import (
    ExtractedFact,
    ExtractedFactWithEmbedding,
    ExtractionResult,
    FactCertainty,
    ReviewItem,
)
from memorymesh.schemas.source import SourceRecord
from memorymesh.schemas.relationship import RelationshipClaim


logger = logging.getLogger(__name__)


def _safe_extraction_error(exc: Exception) -> str:
    """Describe extractor failures without logging credentials from SDK errors."""
    reason = str(exc)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        reason = reason.replace(api_key, "<redacted>")
    reason = re.sub(
        r"(?i)\b(api[_ -]?key|access[_ -]?token|authorization|password|client[_ -]?secret)(\s*[:=]\s*)(?:bearer\s+)?[^\s,;]+",
        r"\1\2<redacted>",
        reason,
    )
    reason = re.sub(
        r"(?i)(https?://[^:/@\s]+:)[^@/\s]+@",
        r"\1<redacted>@",
        reason,
    )
    return f"{type(exc).__name__}: {reason or 'no error details'}"


class ExtractionPipeline:
    """Coordinates independently replaceable extraction components."""

    CONTEXT_KEYS = frozenset(ContextExtractor.PATTERNS)
    SUPPORTED_ATTRIBUTES = frozenset(attribute for attribute, _ in AttributeExtractor.RULES)

    def __init__(
        self,
        known_entities: dict[str, list[str]] | None = None,
        embedding_generator: EmbeddingGenerator | None = None,
        nlp: NlpProcessor | None = None,
        llm_extractor: LLMFactExtractor | None = None,
        rule_based_extractor: RuleBasedFactExtractor | None = None,
    ):
        self.rule_based_extractor = rule_based_extractor or RuleBasedFactExtractor(
            known_entities=known_entities,
            embedding_generator=embedding_generator,
            nlp=nlp,
        )
        self.llm_extractor = llm_extractor
        # Preserve access to the existing component attributes for callers.
        self.nlp = self.rule_based_extractor.nlp
        self.entities = self.rule_based_extractor.entities
        self.attributes = self.rule_based_extractor.attributes
        self.context = self.rule_based_extractor.context
        self.temporal = self.rule_based_extractor.temporal
        self.normalizer = self.rule_based_extractor.normalizer
        self.validator = self.rule_based_extractor.validator
        self.embedding_generator = embedding_generator or self.rule_based_extractor.embedding_generator
        self.uncertainty = UncertaintyDetector()

    def extract(self, text: str, source: SourceRecord) -> ExtractionResult:
        if self.llm_extractor is None:
            logger.warning("LLM extractor is not configured; using rule-based extraction")
            return self._run_rule_based_fallback(text, source)

        try:
            extract_batch = getattr(self.llm_extractor, "extract_batch", None)
            raw_batch = (
                extract_batch(text, source.received_at)
                if callable(extract_batch)
                else self.llm_extractor.extract(text, source.received_at)
            )
            if isinstance(raw_batch, list):
                # Existing extractors implementing the original protocol remain
                # valid property-only providers.
                batch = LLMExtractionBatch(facts=raw_batch)
            else:
                batch = LLMExtractionBatch.model_validate(raw_batch)
            accepted_facts = self._validate_llm_batch(
                batch.facts,
                text,
                source,
            )
            accepted_relationships = self._validate_llm_relationships(
                batch.relationships,
                text,
                source,
            )
        except Exception as exc:
            # The LLM response is atomic: discard it all and run rules once.
            logger.error("Gemini extraction failed: %s", _safe_extraction_error(exc))
            return self._run_rule_based_fallback(text, source)

        logger.info(
            "Gemini extraction succeeded and passed validation (%d fact(s))",
            len(accepted_facts),
        )

        # Embedding is deliberately outside the fallback handler: a model error
        # must propagate and must not trigger a second extraction attempt.
        confirmed_relationships = []
        relationship_reviews = []
        for relationship in accepted_relationships:
            if relationship.certainty == FactCertainty.UNCERTAIN or relationship.valid_from is None:
                reason = (
                    "The extracted relationship is uncertain and requires review before it can become an active relationship memory."
                    if relationship.certainty == FactCertainty.UNCERTAIN
                    else "The relationship validity start is unknown and requires review before active storage."
                )
                relationship_reviews.append(ReviewItem(
                    text=relationship.text,
                    reason=reason,
                    source_id=source.source_id,
                    relationship_snapshot=relationship,
                ))
            else:
                confirmed_relationships.append(relationship)
        logger.info(
            "Gemini extraction validated relationships (%d confirmed, %d review-required)",
            len(confirmed_relationships),
            len(relationship_reviews),
        )
        return self._embed_validated_facts(
            accepted_facts,
            confirmed_relationships,
            relationship_reviews,
        )

    def _run_rule_based_fallback(self, text: str, source: SourceRecord) -> ExtractionResult:
        logger.info("Rule-based fallback started")
        result = self.rule_based_extractor.extract(text, source)
        logger.info("Rule-based fallback completed")
        return result

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        return " ".join(text.split())

    @staticmethod
    def _normalize_timestamp(value: str | None, field_name: str) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError(f"LLM {field_name} must be a valid date/time or null")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            try:
                parsed = datetime.combine(date.fromisoformat(value), time.min, tzinfo=timezone.utc)
            except ValueError as exc:
                raise ValueError(f"LLM {field_name} must be ISO 8601 or a calendar date") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).isoformat()

    def _validate_llm_batch(
        self,
        raw_facts: list[LLMFact],
        input_text: str,
        source: SourceRecord,
    ) -> list[ExtractedFact]:
        if not isinstance(raw_facts, list):
            raise ValueError("LLM must return a list of facts")
        if not raw_facts:
            return []

        normalized_input = self._normalize_whitespace(input_text)
        reference_time = source.received_at
        if reference_time.tzinfo is None or reference_time.utcoffset() is None:
            raise ValueError("SourceRecord.received_at must be timezone-aware")
        reference_time = reference_time.astimezone(timezone.utc)

        facts: list[ExtractedFact] = []
        validator = FactValidator()
        normalizer = Normalizer()
        for raw_fact in raw_facts:
            llm_fact = LLMFact.model_validate(raw_fact)
            fact_text = self._normalize_whitespace(llm_fact.text)
            if not fact_text or fact_text not in normalized_input:
                raise ValueError("LLM fact text is not supported by the original input")
            if llm_fact.attribute not in self.SUPPORTED_ATTRIBUTES:
                raise ValueError(f"Unsupported LLM attribute: {llm_fact.attribute}")
            if not llm_fact.subject.strip() or not llm_fact.value.strip():
                raise ValueError("LLM subject and value must be non-empty")
            if not isinstance(llm_fact.context, dict):
                raise ValueError("LLM context must be an object")
            if set(llm_fact.context) - self.CONTEXT_KEYS:
                raise ValueError("LLM context contains unsupported keys")
            if any(not isinstance(value, str) or not value.strip() for value in llm_fact.context.values()):
                raise ValueError("LLM context values must be non-empty strings")
            if any(
                self._normalize_whitespace(value).casefold() not in fact_text.casefold()
                for value in llm_fact.context.values()
            ):
                raise ValueError("LLM context values are not supported by the fact text")

            valid_from = self._normalize_timestamp(llm_fact.valid_from, "valid_from")
            valid_until = self._normalize_timestamp(llm_fact.valid_until, "valid_until")
            certainty = (
                FactCertainty.UNCERTAIN
                if llm_fact.certainty == FactCertainty.UNCERTAIN
                or self.uncertainty.is_uncertain(fact_text)
                else FactCertainty.CONFIRMED
            )
            end_time = datetime.fromisoformat(valid_until) if valid_until is not None else None
            end_is_historical = end_time is not None and end_time <= reference_time
            if (
                valid_from is None
                and valid_until is not None
                and end_is_historical
            ):
                # A historical end without a stated start has an open,
                # unknown beginning. Never replace it with receipt time.
                pass
            elif valid_from is None and certainty == FactCertainty.CONFIRMED:
                valid_from = reference_time.isoformat()
            start = datetime.fromisoformat(valid_from) if valid_from is not None else None
            end = datetime.fromisoformat(valid_until) if valid_until is not None else None
            if start is not None and end is not None and end < start:
                raise ValueError("LLM validity interval ends before it starts")

            fact = ExtractedFact(
                text=llm_fact.text,
                subject=llm_fact.subject,
                attribute=llm_fact.attribute,
                value=normalizer.normalize(llm_fact.value),
                context=llm_fact.context,
                valid_from=valid_from,
                valid_until=valid_until,
                certainty=certainty,
                source_id=source.source_id,
                created_at=source.received_at,
                expired_at=None,
            )
            evidence_fact = fact.model_copy(update={"text": fact_text})
            if validator.validate(evidence_fact) is not None:
                raise ValueError("LLM fact failed evidence validation")
            facts.append(fact)
        return facts

    def _validate_llm_relationships(
        self,
        raw_relationships: list[RelationshipClaim],
        input_text: str,
        source: SourceRecord,
    ) -> list[RelationshipClaim]:
        """Validate the complete relationship batch as input-supported claims."""
        if not isinstance(raw_relationships, list):
            raise ValueError("LLM relationships must be a list")
        if not raw_relationships:
            return []
        normalized_input = self._normalize_whitespace(input_text)
        if source.received_at.tzinfo is None or source.received_at.utcoffset() is None:
            raise ValueError("SourceRecord.received_at must be timezone-aware")
        reference_time = source.received_at.astimezone(timezone.utc)
        relationships: list[RelationshipClaim] = []
        for raw_claim in raw_relationships:
            claim = RelationshipClaim.model_validate(raw_claim)
            evidence = self._normalize_whitespace(claim.text)
            if not evidence or evidence not in normalized_input:
                raise ValueError("LLM relationship text is not supported by the original input")
            for field_name, value in (
                ("source_entity", claim.source_entity),
                ("predicate", claim.predicate),
                ("target_entity", claim.target_entity),
            ):
                if not value.strip():
                    raise ValueError(f"LLM relationship {field_name} must be non-empty")
                if self._normalize_whitespace(value).casefold() not in evidence.casefold():
                    raise ValueError(f"LLM relationship {field_name} is not supported by its evidence")
            if claim.source_entity.casefold() == claim.target_entity.casefold():
                raise ValueError("LLM relationship source and target must be distinct")
            if set(claim.context) - self.CONTEXT_KEYS:
                raise ValueError("LLM relationship context contains unsupported keys")
            if any(not isinstance(value, str) or not value.strip() for value in claim.context.values()):
                raise ValueError("LLM relationship context values must be non-empty strings")
            if any(
                self._normalize_whitespace(value).casefold() not in evidence.casefold()
                for value in claim.context.values()
            ):
                raise ValueError("LLM relationship context is not supported by its evidence")

            valid_from = self._normalize_timestamp(claim.valid_from, "relationship valid_from")
            valid_until = self._normalize_timestamp(claim.valid_until, "relationship valid_until")
            certainty = (
                FactCertainty.UNCERTAIN
                if claim.certainty == FactCertainty.UNCERTAIN
                or self.uncertainty.is_uncertain(evidence)
                else FactCertainty.CONFIRMED
            )
            end = datetime.fromisoformat(valid_until) if valid_until is not None else None
            end_is_historical = end is not None and end <= reference_time
            if valid_from is None and valid_until is not None and end_is_historical:
                # An unknown historical start stays unknown; do not manufacture
                # a boundary from intake time.
                pass
            elif valid_from is None and certainty == FactCertainty.CONFIRMED:
                valid_from = reference_time.isoformat()
            start = datetime.fromisoformat(valid_from) if valid_from is not None else None
            end = datetime.fromisoformat(valid_until) if valid_until is not None else None
            if start is not None and end is not None and end < start:
                raise ValueError("LLM relationship validity interval ends before it starts")
            relationships.append(claim.model_copy(update={
                "text": claim.text,
                "valid_from": valid_from,
                "valid_until": valid_until,
                "certainty": certainty,
            }))
        return relationships

    def _embed_validated_facts(
        self,
        facts: list[ExtractedFact],
        relationships: list[RelationshipClaim] | None = None,
        relationship_reviews: list[ReviewItem] | None = None,
    ) -> ExtractionResult:
        confirmed = []
        reviews = []
        for fact in facts:
            if fact.certainty == FactCertainty.UNCERTAIN:
                reviews.append(ReviewItem(
                    text=fact.text,
                    reason="The extracted proposition is uncertain and requires review before it can become an active memory.",
                    source_id=fact.source_id,
                    fact_snapshot=fact,
                ))
                continue
            if fact.valid_from is None:
                reviews.append(ReviewItem(
                    text=fact.text,
                    reason=(
                        "Validity start is unknown. The temporal fact was saved for review "
                        "without assigning an inferred start date."
                    ),
                    source_id=fact.source_id,
                    fact_snapshot=fact,
                ))
                continue
            confirmed.append(ExtractedFactWithEmbedding(
                fact=fact,
                embedding=self.embedding_generator.generate(fact.text)
                if self.embedding_generator else None,
            ))
        return ExtractionResult(
            facts=confirmed,
            review_items=[*reviews, *(relationship_reviews or [])],
            relationships=relationships or [],
        )
