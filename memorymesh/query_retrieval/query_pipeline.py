import logging
from datetime import datetime, timezone

from memorymesh.extraction.attribute_extractor import AttributeExtractor
from memorymesh.extraction.context_extractor import ContextExtractor
from memorymesh.extraction.temporal_extractor import TemporalExtractor
from memorymesh.query_retrieval.ambiguity_detector import AmbiguityDetector
from memorymesh.query_retrieval.candidate_retriever import QueryCandidateRetriever
from memorymesh.query_retrieval.gemini_query_understander import GeminiQueryUnderstander
from memorymesh.query_retrieval.response_generator import GeneratedAnswer
from memorymesh.query_retrieval.rule_based_query_understander import RuleBasedQueryUnderstander
from memorymesh.query_retrieval.schemas import LLMQueryUnderstanding, QueryResult, RetrievalQuery
from memorymesh.query_retrieval.query_understander import validate_understanding
from memorymesh.retrieval.schemas import MemoryRecord

logger = logging.getLogger(__name__)


class QueryRetrievalPipeline:
    """Read-only query understanding, context-aware retrieval, and answering."""

    def __init__(self, database, embedding_generator, *, query_understander=None, response_generator=None,
                 candidate_limit: int = 100, clock=None):
        self.database = database
        self.embedding_generator = embedding_generator
        self.query_understander = query_understander
        self.rule_understander = RuleBasedQueryUnderstander()
        self.retriever = QueryCandidateRetriever(database, candidate_limit=candidate_limit)
        self.ambiguity = AmbiguityDetector()
        self.response_generator = response_generator
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    def answer(self, question: str) -> QueryResult:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        reference_timestamp = self.clock()
        if reference_timestamp.tzinfo is None or reference_timestamp.utcoffset() is None:
            raise ValueError("Query reference timestamp must be timezone-aware")
        reference_timestamp = reference_timestamp.astimezone(timezone.utc)

        query = self._understand(question, reference_timestamp)
        embedding = self.embedding_generator.generate(query.semantic_query)
        candidates = self.retriever.retrieve(query, embedding)
        clarification = self.ambiguity.detect(query, candidates)
        if clarification:
            return QueryResult(query=query, candidates=candidates, answer=clarification,
                               clarification_required=True, clarification=clarification)
        if not candidates:
            return QueryResult(
                query=query,
                answer="I don't have a stored memory that establishes an answer to that question.",
            )

        if self.response_generator is None:
            answer = self._evidence_answer(candidates)
        else:
            try:
                generated = self.response_generator.generate(
                    question,
                    [self._memory_evidence(candidate.memory) for candidate in candidates],
                )
                answer = GeneratedAnswer.model_validate(generated).answer.strip()
                if not answer:
                    raise ValueError("Answer generator returned blank text")
            except Exception as exc:
                logger.warning("Response generation failed; returning a deterministic evidence summary (%s)", type(exc).__name__)
                answer = self._evidence_answer(candidates)
        return QueryResult(query=query, candidates=candidates, answer=answer)

    def _understand(self, question: str, reference_timestamp: datetime) -> RetrievalQuery:
        if self.query_understander is None:
            return self.rule_understander.understand(question, reference_timestamp)
        rule_query = self.rule_understander.understand(question, reference_timestamp)
        # An all-history request has no single reference instant. Keep that
        # explicit rule-based intent instead of asking the point-in-time LLM
        # query contract to invent one.
        if rule_query.intent.value == "HISTORY":
            return rule_query
        date_reference = self.rule_understander.temporal.extract_valid_from(
            question, reference_timestamp, fallback_to_reference=False
        )
        parsed_date = datetime.fromisoformat(date_reference) if date_reference else None
        try:
            raw = self.query_understander.understand(question, reference_timestamp)
            interpreted = validate_understanding(
                raw,
                question,
                reference_timestamp,
                supported_attributes={name for name, _ in AttributeExtractor.RULES},
                context_keys=set(ContextExtractor.PATTERNS),
                date_reference=parsed_date,
            )
            if rule_query.entity and interpreted.entity is None:
                raise ValueError("The LLM omitted an entity identified in the question")
            if rule_query.attribute and interpreted.attribute is None:
                raise ValueError("The LLM omitted an attribute identified in the question")
            if rule_query.context and not interpreted.context:
                raise ValueError("The LLM omitted explicit context from the question")
            if rule_query.context and any(
                interpreted.context.get(key, "").casefold() != value.casefold()
                for key, value in rule_query.context.items()
            ):
                raise ValueError("The LLM context differs from the explicit question context")
            return interpreted
        except Exception as exc:
            logger.warning("LLM query understanding failed; using rule-based interpretation (%s)", type(exc).__name__)
            return self.rule_understander.understand(question, reference_timestamp)

    @staticmethod
    def _memory_evidence(memory: MemoryRecord) -> dict:
        return {
            "text": memory.text,
            "subject": memory.subject,
            "attribute": memory.attribute,
            "value": memory.value,
            "context": memory.context,
            "valid_from": memory.valid_from,
            "valid_until": memory.valid_until,
            "source": {
                "source_id": memory.source_id,
                "source_type": memory.source_type,
                "source_ref": memory.source_ref,
                "trust_score": memory.trust_score,
                "supporting_sources": [source.model_dump(mode="json") for source in memory.supporting_sources],
            },
        }

    @classmethod
    def _evidence_answer(cls, candidates) -> str:
        records = []
        for candidate in candidates:
            memory = candidate.memory
            context = ", ".join(f"{key}={value}" for key, value in memory.context.items()) or "unspecified context"
            records.append(
                f"{memory.text} (context: {context}; valid {memory.valid_from} to {memory.valid_until}; "
                f"source: {memory.source_type} {memory.source_ref or memory.source_id})"
            )
        return "Stored memory evidence: " + " | ".join(records)
