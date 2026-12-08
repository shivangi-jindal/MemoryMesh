"""Interactive PowerShell-friendly runner for the existing MemoryMesh engine."""

from datetime import datetime, timezone
import json
import logging
import os
import re
import sys

from memorymesh.consistency_validation.validation_pipeline import ConsistencyValidationPipeline
from memorymesh.database.connection import PostgresConnection
from memorymesh.database.memory_repository import PostgresMemoryRepository
from memorymesh.decision_engine.decision_engine import DecisionEngine
from memorymesh.execution.execution_pipeline import ExecutionPipeline
from memorymesh.execution.memory_writer import MemoryWriter
from memorymesh.extraction.embedding_generator import EmbeddingGenerator
from memorymesh.extraction.gemini_fact_extractor import GeminiConfigurationError, GeminiFactExtractor
from memorymesh.extraction.pipeline import ExtractionPipeline
from memorymesh.extraction.rule_based_extractor import RuleBasedFactExtractor
from memorymesh.relationship_detection.detection_pipeline import DetectionPipeline
from memorymesh.retrieval.retrieval_pipeline import RetrievalPipeline
from memorymesh.query_retrieval.gemini_provider import GeminiQueryProvider
from memorymesh.query_retrieval.gemini_query_understander import GeminiQueryUnderstander
from memorymesh.query_retrieval.gemini_response_generator import GeminiResponseGenerator
from memorymesh.query_retrieval.query_pipeline import QueryRetrievalPipeline
from memorymesh.schemas.source import SourceRecord


logger = logging.getLogger(__name__)

PAGE_SIZE = 10

_ACTIVE_MEMORY_COUNT = """
SELECT count(*) AS count FROM memories
WHERE valid_from <= %s
  AND (valid_until IS NULL OR valid_until > %s)
"""
_PENDING_REVIEW_COUNT = "SELECT count(*) AS count FROM memory_reviews WHERE status = 'PENDING'"
_ACTIVE_MEMORY_PAGE = """
SELECT m.memory_id, m.fact_kind, m.text, m.subject, m.attribute, m.value, m.context,
       m.valid_from, m.valid_until, m.source_id, s.source_type, s.source_ref,
       s.trust_score, m.recorded_at, r.predicate AS relationship_predicate,
       source_entity.canonical_name AS relationship_source,
       target_entity.canonical_name AS relationship_target
FROM memories AS m
JOIN source_records AS s ON s.source_id = m.source_id
LEFT JOIN memory_relationships AS r ON r.memory_id = m.memory_id
LEFT JOIN entities AS source_entity ON source_entity.entity_id = r.source_entity_id
LEFT JOIN entities AS target_entity ON target_entity.entity_id = r.target_entity_id
WHERE m.valid_from <= %s
  AND (m.valid_until IS NULL OR m.valid_until > %s)
ORDER BY m.subject_normalized, m.attribute, m.context::text, m.valid_from DESC, m.recorded_at DESC
LIMIT %s OFFSET %s
"""
_TIMELINE_QUERY = """
SELECT m.memory_id, m.fact_kind, m.text, m.subject, m.attribute, m.value, m.context,
       m.valid_from, m.valid_until, m.expired_at, m.recorded_at,
       m.source_id, s.source_type, s.source_ref, s.trust_score
FROM memories AS m
JOIN source_records AS s ON s.source_id = m.source_id
WHERE m.subject_normalized = lower(btrim(%s))
  AND m.attribute = %s
ORDER BY m.context::text, m.valid_from NULLS FIRST, m.recorded_at, m.memory_id
"""


def _safe_error(exc: Exception) -> str:
    message = str(exc)
    dsn = os.environ.get("MEMORYMESH_DATABASE_URL")
    if dsn:
        message = message.replace(dsn, "<redacted database URL>")
    message = re.sub(
        r"(?i)(postgres(?:ql)?://[^:/@\s]+:)[^@\s]+@",
        r"\1<redacted>@",
        message,
    )
    message = re.sub(r"(?i)(password=)[^&\s]+", r"\1<redacted>", message)
    return message


class _ExtractionStatusHandler(logging.Handler):
    """Render the existing extraction pipeline's Gemini status logs in the CLI."""

    def __init__(self, output_fn):
        super().__init__(level=logging.INFO)
        self.output_fn = output_fn

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("Gemini API request started"):
            self.output_fn(f"Gemini API: request started ({message.partition('(')[2].rstrip(')')})")
        elif message.startswith("Gemini API response received"):
            self.output_fn("Gemini API: response received")
        elif message.startswith("Gemini extraction succeeded and passed validation"):
            self.output_fn(message)
        elif message.startswith("Gemini extraction failed:"):
            self.output_fn(message)
        elif message.startswith("Gemini query-understanding request started"):
            self.output_fn("Gemini query understanding: request started")
        elif message.startswith("Gemini query-understanding response received"):
            self.output_fn("Gemini query understanding: response received")
        elif message.startswith("Gemini response-generation request started"):
            self.output_fn("Gemini answer generation: request started")
        elif message.startswith("Gemini response-generation response received"):
            self.output_fn("Gemini answer generation: response received")
        elif message.startswith("LLM query understanding failed;"):
            self.output_fn(f"Gemini query understanding failed; using rule-based interpretation ({message.partition('(')[2].rstrip(')')})")
        elif message.startswith("Response generation failed;"):
            self.output_fn(f"Gemini answer generation failed; using stored evidence ({message.partition('(')[2].rstrip(')')})")
        elif message.startswith("LLM extractor is not configured"):
            self.output_fn("Gemini API: not configured; using rule-based extraction")
        elif message == "Rule-based fallback started":
            self.output_fn("Rule-based fallback: started")
        elif message == "Rule-based fallback completed":
            self.output_fn("Rule-based fallback: completed")


def _run_with_gemini_status(operation, output_fn):
    """Show actual Gemini/fallback events emitted by an existing pipeline."""
    handler = _ExtractionStatusHandler(output_fn)
    loggers = (
        logging.getLogger("memorymesh.extraction.pipeline"),
        logging.getLogger("memorymesh.extraction.gemini_fact_extractor"),
        logging.getLogger("memorymesh.query_retrieval.gemini_query_understander"),
        logging.getLogger("memorymesh.query_retrieval.gemini_response_generator"),
        logging.getLogger("memorymesh.query_retrieval.query_pipeline"),
    )
    prior_levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
    try:
        return operation()
    finally:
        for logger, level in zip(loggers, prior_levels):
            logger.removeHandler(handler)
            logger.setLevel(level)


def _extract_with_status(extraction, text, source, output_fn):
    return _run_with_gemini_status(lambda: extraction.extract(text, source), output_fn)


def _ansi(text: str, code: str) -> str:
    """Use color only when the current terminal is likely to support ANSI."""
    if not getattr(sys.stdout, "isatty", lambda: False)():
        return text
    if os.name == "nt" and not any(os.environ.get(key) for key in ("WT_SESSION", "ANSICON", "TERM")):
        return text
    return f"\033[{code}m{text}\033[0m"


def _section(output_fn, title: str) -> None:
    output_fn("")
    output_fn(_ansi(f"  {title}", "1;36"))
    output_fn("  " + "-" * max(18, len(title)))


def _database_for_runtime(runtime):
    retrieval = runtime[1]
    if hasattr(retrieval, "database"):
        return retrieval.database
    return retrieval.entity.database


def _fetch_rows(database, query: str, parameters: tuple = ()):
    fetch = getattr(database, "fetch_all", None)
    if not callable(fetch):
        raise RuntimeError("This database connection does not expose read-only query access")
    return fetch(query, parameters)


def _dashboard_status(runtime, output_fn) -> None:
    now = datetime.now(timezone.utc)
    try:
        database = _database_for_runtime(runtime)
        connected = _fetch_rows(database, "SELECT 1 AS connected", ())[0]["connected"] == 1
    except Exception as exc:
        output_fn(_ansi(f"Database: connection check failed ({_safe_error(exc)})", "31"))
        output_fn("Memory counts are unavailable until the database connection is restored.")
        return

    output_fn(_ansi("Database: connected; startup schema checks passed", "32") if connected else "Database: unavailable")
    try:
        active = _fetch_rows(database, _ACTIVE_MEMORY_COUNT, (now, now))[0]["count"]
        pending = _fetch_rows(database, _PENDING_REVIEW_COUNT, ())[0]["count"]
    except Exception as exc:
        output_fn(f"Memory counts unavailable ({_safe_error(exc)}).")
        return
    output_fn(f"Currently valid memories: {active}")
    output_fn(f"Pending reviews: {pending}")


def _format_context(context) -> str:
    return json.dumps(context or {}, ensure_ascii=False, sort_keys=True)


def _show_active_memories(runtime, input_fn, output_fn) -> None:
    database = _database_for_runtime(runtime)
    now = datetime.now(timezone.utc)
    try:
        total = _fetch_rows(database, _ACTIVE_MEMORY_COUNT, (now, now))[0]["count"]
    except Exception as exc:
        output_fn(f"Could not count active memories ({_safe_error(exc)}).")
        return
    if not total:
        output_fn("There are no currently valid stored memories.")
        return

    page = 0
    while True:
        try:
            rows = _fetch_rows(database, _ACTIVE_MEMORY_PAGE, (now, now, PAGE_SIZE, page * PAGE_SIZE))
        except Exception as exc:
            output_fn(f"Could not load active memories ({_safe_error(exc)}).")
            return
        _section(output_fn, f"Active memories — page {page + 1} of {(total + PAGE_SIZE - 1) // PAGE_SIZE}")
        for row in rows:
            if row["fact_kind"] == "relationship":
                title = (
                    f"{row['relationship_source'] or row['subject']} "
                    f"-[{row['relationship_predicate'] or row['attribute']}]-> "
                    f"{row['relationship_target'] or row['value']}"
                )
            else:
                title = f"{row['subject']} · {row['attribute']} = {row['value']}"
            output_fn(title)
            output_fn(f"  {row['text']}")
            output_fn(
                f"  context={_format_context(row['context'])} | valid {row['valid_from']} → "
                f"{row['valid_until'] or 'no known end'}"
            )
            output_fn(
                f"  source={row['source_type']} {row['source_ref'] or row['source_id']} | "
                f"trust={row['trust_score']} | memory={row['memory_id']}"
            )
        choices = "[N]ext page  [P]revious page  [0] Main menu" if total > PAGE_SIZE else "[0] Main menu"
        action = input_fn(f"\n{choices}: ").strip().casefold()
        if action in {"0", "q", "b", "back"}:
            return
        if action in {"n", "next"} and (page + 1) * PAGE_SIZE < total:
            page += 1
        elif action in {"p", "previous", "prev"} and page > 0:
            page -= 1
        else:
            output_fn("Choose a displayed page option.")


def _show_timeline(runtime, input_fn, output_fn) -> None:
    subject = input_fn("Entity name (blank to return): ").strip()
    if not subject:
        return
    attribute = input_fn("Attribute (for example, python_version): ").strip()
    if not attribute:
        output_fn("Enter an attribute to view its timeline.")
        return
    try:
        rows = _fetch_rows(_database_for_runtime(runtime), _TIMELINE_QUERY, (subject, attribute))
    except Exception as exc:
        output_fn(f"Could not load this timeline ({_safe_error(exc)}).")
        return
    if not rows:
        output_fn("No confirmed memory records matched that entity and attribute.")
        return

    now = datetime.now(timezone.utc)
    _section(output_fn, f"Timeline — {subject} · {attribute}")
    last_context = None
    for row in rows:
        context = _format_context(row["context"])
        if context != last_context:
            output_fn(f"\nContext: {context}")
            last_context = context
        start, end = row["valid_from"], row["valid_until"]
        if start is None:
            state = "Start unknown"
        elif start > now:
            state = "Future-dated"
        elif end is not None and end <= now:
            state = "Historical"
        else:
            state = "Currently valid"
        output_fn(f"  {row['value']} — {state}")
        output_fn(f"    valid {start or 'unknown start'} → {end or 'no known end'}")
        output_fn(f"    {row['text']} | memory={row['memory_id']}")
        output_fn(f"    source={row['source_type']} {row['source_ref'] or row['source_id']}")
    output_fn("\nEach record is shown with its stored interval and context; overlapping periods are not merged.")


def _show_reviews(runtime, output_fn) -> None:
    try:
        pending = runtime[-1].list_pending_reviews()
    except Exception as exc:
        output_fn(f"Could not load pending reviews ({type(exc).__name__}): {_safe_error(exc)}")
        return
    _section(output_fn, f"Review center — {len(pending)} pending")
    if not pending:
        output_fn("No facts are pending review.")
        return
    for item in pending:
        fact = item.fact
        if hasattr(fact, "subject"):
            description = f"{fact.subject}.{fact.attribute} = {fact.value}"
        elif hasattr(fact, "source_entity"):
            description = f"{fact.source_entity} -[{fact.predicate}]-> {fact.target_entity}"
        else:
            description = "No structured details were extractable"
        output_fn(f"{item.status.value} · {item.review_id} · {fact.text}")
        output_fn(f"  {description}")
        output_fn(f"  context={_format_context(getattr(fact, 'context', {}))}")
        output_fn(
            f"  valid {getattr(fact, 'valid_from', None)} → {getattr(fact, 'valid_until', None)}"
        )
        output_fn(
            f"  source={item.source_type} {item.source_ref or item.source_id} | "
            f"trust={item.trust_score} | received={item.received_at}"
        )
        output_fn(f"  Review reason: {item.reason}")
    output_fn("\nThis is a read-only review view; the existing engine does not expose approval or dismissal here.")


def _build_runtime():
    database = PostgresConnection()
    embedder = EmbeddingGenerator()
    # Initialization applies bundled migrations and verifies pgvector and the
    # configured embedding dimension before the CLI proceeds.
    database.initialize(embedder.output_dimension)

    rule_based_extractor = RuleBasedFactExtractor(embedding_generator=embedder)
    try:
        llm_extractor = GeminiFactExtractor()
    except GeminiConfigurationError as exc:
        # A missing key is a supported local mode: ExtractionPipeline uses rules.
        logger.warning("Gemini extractor not initialized: %s; rule-based fallback will be used", exc)
        llm_extractor = None
    extraction = ExtractionPipeline(
        embedding_generator=embedder,
        llm_extractor=llm_extractor,
        rule_based_extractor=rule_based_extractor,
    )
    retrieval = RetrievalPipeline(database)
    relationships = DetectionPipeline()
    decisions = DecisionEngine()
    validation = ConsistencyValidationPipeline()
    writer = MemoryWriter(PostgresMemoryRepository(database))
    execution = ExecutionPipeline(writer)
    return extraction, retrieval, relationships, decisions, validation, execution


def _prompt_source(input_fn, output_fn, reference_timestamp: datetime | None = None) -> SourceRecord | None:
    source_type = input_fn("Source type [direct_user]: ").strip() or "direct_user"
    source_ref = input_fn("Source reference [optional]: ").strip() or None
    try:
        return SourceRecord(
            source_type=source_type,
            source_ref=source_ref,
            received_at=reference_timestamp or datetime.now(timezone.utc),
        )
    except (TypeError, ValueError) as exc:
        output_fn(f"Invalid source details: {_safe_error(exc)}. Please enter the fact again.")
        return None


def _show_fact_result(index, extracted, runtime, source, output_fn):
    _, retrieval, relationships, decisions, validation, execution = runtime
    fact = extracted.fact
    _section(output_fn, f"Information {index} — processing report")
    output_fn("1. Input received; source details captured.")
    output_fn("2. Extracted fact")
    output_fn(f"  {fact.text}")
    output_fn(f"  {fact.subject} · {fact.attribute} = {fact.value}")
    output_fn(
        f"context={fact.context} | valid_from={fact.valid_from} | "
        f"valid_until={fact.valid_until} | created_at={fact.created_at} | expired_at={fact.expired_at}"
    )
    output_fn(f"embedding={len(extracted.embedding or [])} dimensions")

    output_fn("3. Existing memories checked at the fact's effective date")
    retrieved = retrieval.retrieve(extracted, top_k=10)
    output_fn(f"  {len(retrieved.candidates)} matching candidate(s)")
    for candidate in retrieved.candidates:
        memory = candidate.memory
        output_fn(
            f"  {memory.memory_id}: {memory.subject}.{memory.attribute}={memory.value}; "
            f"context={memory.context}; matched_by={candidate.matched_by}; "
            f"valid={memory.valid_from} → {memory.valid_until}; "
            f"relevance={candidate.relevance_score:.3f}"
        )

    output_fn("4. Relationship checks")
    detected = relationships.compare(extracted, retrieved)
    for comparison in detected.comparisons:
        output_fn(
            f"  {comparison.existing_memory_id}: {comparison.relationship.value} — "
            f"{comparison.reason}"
        )
    if not detected.comparisons:
        output_fn("  No existing candidates to compare.")

    output_fn("5. Decision")
    decision = decisions.decide(extracted, source, retrieved, detected)
    decision_actions = [item.action.value for item in decision.decisions]
    if decision.action is not None:
        decision_actions.append(decision.action.value)
    decision_label = ", ".join(dict.fromkeys(decision_actions)) or decision.status.value
    output_fn(f"  {decision_label} — {decision.reason}")
    for item in decision.decisions:
        output_fn(
            f"  {item.existing_memory_id}: {item.action.value} "
            f"(relationship={item.relationship.value}, target={item.target_memory_id}) — {item.reason}"
        )

    output_fn("6. Proposed-state validation")
    validated = validation.validate(decision, retrieved)
    validation_code = "32" if validated.status.value == "CLEAR" else "33" if validated.status.value == "NEEDS_REVIEW" else "31"
    output_fn(_ansi(f"  {validated.status.value}", validation_code))
    for finding in validated.findings:
        output_fn(f"  {finding.finding_type.value}: {finding.explanation}")
    if not validated.findings:
        output_fn("  No validation findings.")

    output_fn("7. Database execution")
    result = execution.execute(decision, validated, extracted, source)
    execution_code = "32" if result.status.value == "COMPLETED" else "33" if result.status.value == "NEEDS_REVIEW" else "31" if result.status.value in {"FAILED", "PARTIAL"} else "36"
    output_fn(_ansi(f"  {result.status.value}", execution_code))
    if result.review_id:
        output_fn(f"  Saved for review as {result.review_id}.")
    if result.review_error:
        output_fn(f"  Review persistence failed: {result.review_error}")
    if not result.outcomes:
        output_fn("  No database operation was started.")
    for outcome in result.outcomes:
        detail = f" — {outcome.error}" if outcome.error else ""
        output_fn(f"  {outcome.memory_id}: {outcome.status.value}{detail}")
        if outcome.review_id:
            output_fn(f"    Saved for review as {outcome.review_id}.")

    incoming_write_succeeded = any(
        outcome.memory_id == fact.memory_id
        and outcome.operation.value == "STORE_ACCEPTED"
        and outcome.status.value == "SUCCEEDED"
        for outcome in result.outcomes
    )
    if incoming_write_succeeded:
        replacements = [
            item.target_memory_id for item in decision.decisions
            if item.action.value == "REPLACE" and item.target_memory_id
        ]
        if replacements:
            output_fn(
                f"  Replacement completed for {', '.join(replacements)}. "
                "The prior memory remains in history with its validity interval closed."
            )
        elif any(item.action.value == "ADD" for item in decision.decisions) or (
            decision.action is not None and decision.action.value == "ADD"
        ):
            output_fn("  The incoming fact was stored as a new confirmed memory.")
    if any(item.action.value == "RETAIN" for item in decision.decisions) and result.outcomes:
        if all(outcome.status.value == "SUCCEEDED" for outcome in result.outcomes):
            output_fn("  The canonical memory was retained; the incoming source was attached as supporting evidence.")

    return {
        "text": fact.text,
        "memory_id": fact.memory_id,
        "decision": decision_label,
        "relationships": [item.relationship.value for item in decision.decisions],
        "validation": validated.status.value,
        "execution": result.status.value,
        "reason": decision.reason,
    }


def _build_query_pipeline(runtime):
    """Build the read-only query workflow without changing the write runtime API."""
    extraction = runtime[0]
    provider = GeminiQueryProvider.from_environment() if extraction.llm_extractor is not None else None
    return QueryRetrievalPipeline(
        database=runtime[1].entity.database,
        embedding_generator=extraction.embedding_generator,
        query_understander=GeminiQueryUnderstander(provider) if provider else None,
        response_generator=GeminiResponseGenerator(provider) if provider else None,
    )


def _show_query_result(result, output_fn):
    query = result.query
    _section(output_fn, "Memory answer")
    output_fn(f"Question: {query.original_question}")
    query_kind = "Current-state" if query.intent.value == "CURRENT" else "Historical/as-of"
    output_fn(f"Query type: {query_kind} · {query.intent.value}")
    output_fn(
        f"entity={query.entity}; attribute={query.attribute}; context={query.context}; "
        f"intent={query.intent.value}; reference_time={query.reference_time.isoformat()}"
    )
    output_fn(f"Evidence: {len(result.candidates)} matching memory record(s)")
    for candidate in result.candidates:
        memory = candidate.memory
        output_fn(
            f"  {memory.memory_id}: {memory.subject}.{memory.attribute}={memory.value}; "
            f"context={memory.context}; valid={memory.valid_from}..{memory.valid_until}; "
            f"matched_by={candidate.matched_by}; sources={len(memory.supporting_sources)}"
        )
        output_fn(
            f"    source={memory.source_type} {memory.source_ref or memory.source_id}; "
            f"trust={memory.trust_score}; supporting_sources="
            f"{[(source.source_type, source.source_ref, source.trust_score) for source in memory.supporting_sources]}"
        )
    if result.clarification_required:
        output_fn(f"\nClarification needed: {result.clarification}")
    else:
        output_fn(f"\nAnswer: {result.answer}")


def main(input_fn=None, output_fn=print) -> int:
    """Run the interactive terminal interface over the existing engine services."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    read = input if input_fn is None else input_fn
    try:
        output_fn(_ansi("MEMORYMESH", "1;36"))
        output_fn("Conflict-Aware Long-Term AI Memory")
        output_fn("Starting services and checking PostgreSQL, pgvector, and schema...")
        runtime = _build_runtime()
    except Exception as exc:
        output_fn(f"Startup failed ({type(exc).__name__}): {_safe_error(exc)}")
        output_fn(
            "Check MEMORYMESH_DATABASE_URL, PostgreSQL/pgvector availability, "
            "the database role's migration permissions, and installed NLP/embedding dependencies."
        )
        return 1

    query_pipeline = None
    activity = []
    while True:
        _section(output_fn, "MemoryMesh dashboard")
        _dashboard_status(runtime, output_fn)
        output_fn("\n  1. Add new information")
        output_fn("  2. Ask Memory")
        output_fn("  3. Explore active memories")
        output_fn("  4. View a memory timeline")
        output_fn("  5. Review pending information")
        output_fn("  6. View this session's activity")
        output_fn("  7. Exit")
        try:
            choice = read("\nChoose an option [1-7]: ").strip().casefold()
        except (EOFError, KeyboardInterrupt):
            output_fn("Exiting MemoryMesh.")
            return 0

        if choice in {"7", "exit", "quit", "q"}:
            output_fn("Exiting MemoryMesh.")
            return 0
        if choice == "1":
            try:
                text = read("Enter information to remember (blank to return): ").strip()
                if not text:
                    continue
                reference_timestamp = datetime.now(timezone.utc)
                source = _prompt_source(read, output_fn, reference_timestamp)
                if source is None:
                    continue
                extraction, *_ = runtime
                extracted_result = _extract_with_status(extraction, text, source, output_fn)
                _section(output_fn, "Extraction result")
                review_ids = []
                for review_item in extracted_result.review_items:
                    review_id = runtime[-1].store_for_review(source, review_item)
                    review_ids.append(review_id)
                    output_fn(_ansi(f"REVIEW REQUIRED · {review_id}", "33"))
                    output_fn(f"  {review_item.text}")
                    output_fn(f"  Reason: {review_item.reason}")
                for relationship in extracted_result.relationships:
                    output_fn(
                        f"Relationship extracted: {relationship.source_entity} "
                        f"-[{relationship.predicate}]-> {relationship.target_entity}; "
                        f"context={_format_context(relationship.context)}; "
                        f"valid={relationship.valid_from} → {relationship.valid_until}."
                    )
                    output_fn("Relationship claims are not yet connected to the property decision/write pipeline.")
                if not extracted_result.facts and not extracted_result.relationships:
                    output_fn("No supported facts were extracted; later steps were not run and nothing was written.")
                    activity.append({
                        "text": text, "decision": "No fact extracted", "validation": "Not run",
                        "execution": "Not run", "reason": "Extraction returned no supported facts.",
                    })
                    continue
                if not extracted_result.facts:
                    output_fn("No property facts were extracted; property decision steps were not run.")
                    activity.append({
                        "text": text, "decision": "Relationship extraction only", "validation": "Not run",
                        "execution": "Not run", "reason": "Relationship write pipeline is not available.",
                    })
                    continue
                for index, extracted in enumerate(extracted_result.facts, start=1):
                    record = _show_fact_result(index, extracted, runtime, source, output_fn)
                    if record:
                        activity.append(record)
                if review_ids:
                    activity.append({
                        "text": text, "decision": "REVIEW REQUIRED", "validation": "Review",
                        "execution": "Saved to review queue", "reason": f"Review ID(s): {', '.join(review_ids)}",
                    })
            except (EOFError, KeyboardInterrupt):
                output_fn("Returning to the dashboard.")
            except Exception as exc:
                output_fn(_ansi(f"Could not process that information ({type(exc).__name__}).", "31"))
                output_fn(_safe_error(exc))
                activity.append({
                    "text": text if "text" in locals() else "",
                    "decision": "Processing failed", "validation": "Not completed",
                    "execution": "Not completed", "reason": _safe_error(exc),
                })
            continue

        if choice == "2":
            try:
                question = read("Ask a question (blank to return): ").strip()
                if not question:
                    continue
                if query_pipeline is None:
                    query_pipeline = _build_query_pipeline(runtime)
                result = _run_with_gemini_status(
                    lambda: query_pipeline.answer(question), output_fn
                )
                _show_query_result(result, output_fn)
                activity.append({
                    "text": question, "decision": "Read-only query", "validation": "Not applicable",
                    "execution": "No write performed", "reason": result.answer,
                })
            except (EOFError, KeyboardInterrupt):
                output_fn("Returning to the dashboard.")
            except Exception as exc:
                output_fn(_ansi(f"Question could not be answered ({type(exc).__name__}).", "31"))
                output_fn(_safe_error(exc))
            continue

        if choice == "3":
            _show_active_memories(runtime, read, output_fn)
            continue

        if choice == "4":
            try:
                _show_timeline(runtime, read, output_fn)
            except (EOFError, KeyboardInterrupt):
                output_fn("Returning to the dashboard.")
            continue

        if choice == "5":
            try:
                _show_reviews(runtime, output_fn)
            except Exception as exc:
                output_fn(f"Could not load reviews ({_safe_error(exc)}).")
            continue

        if choice == "6":
            _section(output_fn, f"Activity history — this session ({len(activity)} item(s))")
            if not activity:
                output_fn("No processing activity has occurred in this session yet.")
            for index, item in enumerate(activity, start=1):
                output_fn(f"{index}. {item['text']}")
                output_fn(
                    f"  Decision: {item['decision']} | Validation: {item['validation']} | "
                    f"Execution: {item['execution']}"
                )
                output_fn(f"  Detail: {item['reason']}")
            output_fn("This history is kept in the CLI session; the backend has no persistent activity log.")
            continue

        output_fn("Choose a number from 1 to 7.")


if __name__ == "__main__":
    raise SystemExit(main())
