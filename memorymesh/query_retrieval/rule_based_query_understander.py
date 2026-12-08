import re
from datetime import datetime, timezone

from memorymesh.extraction.attribute_extractor import AttributeExtractor
from memorymesh.extraction.context_extractor import ContextExtractor
from memorymesh.extraction.temporal_extractor import TemporalExtractor
from memorymesh.query_retrieval.schemas import QueryIntent, RetrievalQuery


class RuleBasedQueryUnderstander:
    """Conservative query interpretation using the existing fact vocabulary."""

    _ALL_HISTORY = re.compile(r"\b(?:historically|history|over time|timeline|historical versions?)\b", re.I)
    _TRAILING_TEMPORAL_QUALIFIER = re.compile(
        r"\s+(?:currently|current|now|historically|historical|previously|formerly)\s*$", re.I
    )

    _ENTITY_PATTERNS = (
        re.compile(r"\bdoes\s+(.+?)\s+(?:use|run|have|host|store|support|serve)\b", re.I),
        re.compile(r"\bwhat\s+.+?\s+(?:does|did)\s+(.+?)\s+(?:use|run|have|host|store|support|serve)\b", re.I),
        re.compile(r"\b(?:for|about)\s+([\w][\w .'-]*?)(?=\s+(?:in|on|at|during|as of)\b|[?.!,]|$)", re.I),
        re.compile(r"\b(?:is|was)\s+([\w][\w .'-]*?)\s+(?:running|using|hosting|configured)\b", re.I),
        re.compile(r"\bwhat\s+is\s+([\w][\w .'-]*?)['’]s\s+", re.I),
    )

    def __init__(self, temporal_extractor: TemporalExtractor | None = None):
        self.context_extractor = ContextExtractor()
        self.temporal = temporal_extractor or TemporalExtractor()
        self.attributes = AttributeExtractor()

    def understand(self, question: str, reference_timestamp: datetime) -> RetrievalQuery:
        if reference_timestamp.tzinfo is None or reference_timestamp.utcoffset() is None:
            raise ValueError("reference_timestamp must be timezone-aware")
        attribute = self._attribute(question)
        entity = self._entity(question)
        context = self.context_extractor.extract(question) or None
        extracted_time = self.temporal.extract_valid_from(
            question,
            reference_timestamp,
            fallback_to_reference=False,
        )
        if extracted_time is not None:
            reference_time = datetime.fromisoformat(extracted_time).astimezone(timezone.utc)
            intent = QueryIntent.HISTORICAL
        elif self._ALL_HISTORY.search(question):
            # This is the timeline cutoff, not a point-in-time query. The
            # retriever includes memories ending before the cutoff as well.
            reference_time = reference_timestamp.astimezone(timezone.utc)
            intent = QueryIntent.HISTORY
        else:
            reference_time = reference_timestamp.astimezone(timezone.utc)
            intent = QueryIntent.CURRENT
        return RetrievalQuery(
            original_question=question,
            semantic_query=question,
            entity=entity,
            attribute=attribute,
            context=context,
            reference_time=reference_time,
            intent=intent,
        )

    def _attribute(self, question: str) -> str | None:
        lower = question.casefold()
        for attribute, pattern in self.attributes.RULES:
            if re.search(pattern, question, re.I):
                return attribute
            cues = {
                "python_version": ("python",),
                "node_version": ("node",),
                "database": ("database", "db", "postgres", "mysql", "mariadb", "mongodb", "sqlite", "redis"),
                "memory": ("memory", "ram"),
                "cpu": ("cpu", "core", "vcpu"),
                "environment": ("environment", "production", "prod", "staging", "stage", "development", "dev", "testing", "test"),
            }.get(attribute, ())
            if any(re.search(rf"\b{re.escape(cue)}\b", lower) for cue in cues):
                return attribute
        return None

    def _entity(self, question: str) -> str | None:
        for pattern in self._ENTITY_PATTERNS:
            match = pattern.search(question)
            if match:
                entity = match.group(1).strip(" \t\r\n'\".,?!")
                entity = self._TRAILING_TEMPORAL_QUALIFIER.sub("", entity).strip()
                if entity and entity.casefold() not in {"it", "they", "we", "you"}:
                    return entity
        return None
