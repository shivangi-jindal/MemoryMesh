from memorymesh.cli import main
from memorymesh.retrieval.schemas import RetrievalResult
from memorymesh.schemas.memory import (
    ExtractedFact,
    ExtractedFactWithEmbedding,
    ExtractionResult,
    FactCertainty,
    ReviewItem,
)
import hashlib


class FakeEmbeddingGenerator:
    def __init__(self):
        self.output_dimension = 3
        self.model_name = "test-embedding-model"


class FakeDatabase:
    def __init__(self):
        self.initialized_with = None

    def initialize(self, dimension):
        self.initialized_with = dimension
        return {"embedding_dimension": dimension}

    def fetch_all(self, query, _parameters):
        if "SELECT 1 AS connected" in query:
            return [{"connected": 1}]
        if "count(*) AS count FROM memories" in query:
            return [{"count": 0}]
        if "count(*) AS count FROM memory_reviews" in query:
            return [{"count": 0}]
        return []


class FakeExtractionPipeline:
    instances = []

    def __init__(self, embedding_generator, llm_extractor=None, rule_based_extractor=None):
        self.embedding_generator = embedding_generator
        self.llm_extractor = llm_extractor
        self.rule_based_extractor = rule_based_extractor
        self.count = 0
        self.instances.append(self)

    def extract(self, text, source):
        self.count += 1
        fact = ExtractedFact(
            memory_id=f"M{self.count}",
            text=text,
            subject="Server A",
            attribute="python_version",
            value=f"3.{10 + self.count}",
            context={"environment": "production"},
            source_id=source.source_id,
        )
        return ExtractionResult(facts=[ExtractedFactWithEmbedding(
            fact=fact,
            embedding=[0.1, 0.2, 0.3],
        )])


class FakeRetrievalPipeline:
    def __init__(self, database):
        self.database = database
        self.calls = 0

    def retrieve(self, extracted, top_k=10):
        self.calls += 1
        return RetrievalResult(candidates=[], top_k=top_k, total_unique_candidates=0)


class FakeMemoryRepository:
    instances = []

    def __init__(self, database):
        self.database = database
        self.calls = []
        self.review_calls = []
        self.instances.append(self)

    def store_accepted(self, source, accepted_fact, **kwargs):
        self.calls.append((source, accepted_fact, kwargs))
        return accepted_fact.fact.memory_id

    def store_for_review(self, source, review_item):
        self.review_calls.append((source, review_item))
        if review_item.fact_snapshot is not None:
            return review_item.fact_snapshot.memory_id
        if review_item.relationship_snapshot is not None:
            return "R-RELATIONSHIP"
        return "R-" + hashlib.sha256(
            f"{source.source_id}\0{review_item.text}".encode("utf-8")
        ).hexdigest()[:24]

    def list_pending_reviews(self):
        from types import SimpleNamespace
        return [
            SimpleNamespace(
                review_id=(item.fact_snapshot.memory_id if item.fact_snapshot else "R-RELATIONSHIP"
                    if item.relationship_snapshot else (
                    "R-" + hashlib.sha256(
                        f"{source.source_id}\0{item.text}".encode("utf-8")
                    ).hexdigest()[:24]
                )),
                fact=item.fact_snapshot or item.relationship_snapshot or SimpleNamespace(text=item.text),
                reason=item.reason,
                status=SimpleNamespace(value="PENDING"),
                source_id=source.source_id,
                source_type=source.source_type,
                source_ref=source.source_ref,
                trust_score=source.trust_score,
                event_date=source.event_date,
                received_at=source.received_at,
            )
            for source, item in self.review_calls
        ]


def test_cli_runs_existing_pipeline_for_multiple_entered_facts(monkeypatch, caplog):
    import memorymesh.cli as cli

    FakeMemoryRepository.instances.clear()
    database = FakeDatabase()
    monkeypatch.setattr(cli, "PostgresConnection", lambda: database)
    monkeypatch.setattr(cli, "EmbeddingGenerator", FakeEmbeddingGenerator)
    monkeypatch.setattr(cli, "ExtractionPipeline", FakeExtractionPipeline)
    class FakeRuleBasedExtractor:
        def __init__(self, embedding_generator):
            self.embedding_generator = embedding_generator

    monkeypatch.setattr(cli, "RuleBasedFactExtractor", FakeRuleBasedExtractor)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "RetrievalPipeline", FakeRetrievalPipeline)
    monkeypatch.setattr(cli, "PostgresMemoryRepository", FakeMemoryRepository)

    answers = iter([
        "1", "Server A uses Python 3.11.", "", "",
        "1", "Server A now uses Python 3.12.", "", "",
        "7",
    ])
    messages = []
    prompts = []

    status = main(input_fn=lambda prompt: prompts.append(prompt) or next(answers), output_fn=messages.append)

    assert status == 0, messages
    assert database.initialized_with == 3
    assert len(FakeExtractionPipeline.instances) == 1
    assert isinstance(FakeExtractionPipeline.instances[0].rule_based_extractor, FakeRuleBasedExtractor)
    assert FakeExtractionPipeline.instances[0].llm_extractor is None
    repository = FakeMemoryRepository.instances[0]
    assert [call[1].fact.memory_id for call in repository.calls] == ["M1", "M2"]
    assert all(call[0].source_type == "direct_user" for call in repository.calls)
    assert all(call[0].received_at.tzinfo is not None for call in repository.calls)
    assert not any("Event date" in prompt for prompt in prompts)
    assert all(call[2] == {} for call in repository.calls)
    displayed = "\n".join(messages)
    assert "Gemini extractor not initialized" in caplog.text
    for stage in ("Extracted fact", "Existing memories checked", "Relationship checks", "Decision", "Proposed-state validation", "Database execution"):
        assert stage in displayed
    assert "CLEAR" in displayed
    assert "SUCCEEDED" in displayed
    assert "Exiting MemoryMesh." in displayed


def test_cli_fails_clearly_when_database_configuration_is_missing(monkeypatch):
    import memorymesh.cli as cli

    def no_database():
        raise ValueError("Pass a PostgreSQL DSN or set MEMORYMESH_DATABASE_URL")

    monkeypatch.setattr(cli, "PostgresConnection", no_database)
    messages = []

    status = main(input_fn=lambda _prompt: "exit", output_fn=messages.append)

    assert status == 1
    assert any("MEMORYMESH_DATABASE_URL" in message for message in messages)


def test_runtime_injects_gemini_and_rule_extractors_without_making_api_request(monkeypatch):
    import memorymesh.cli as cli

    database = FakeDatabase()
    monkeypatch.setattr(cli, "PostgresConnection", lambda: database)
    monkeypatch.setattr(cli, "EmbeddingGenerator", FakeEmbeddingGenerator)

    class FakeRuleBasedExtractor:
        def __init__(self, embedding_generator):
            self.embedding_generator = embedding_generator

    class FakeGeminiExtractor:
        pass

    class CapturingExtractionPipeline:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    gemini = FakeGeminiExtractor()
    monkeypatch.setenv("GEMINI_API_KEY", "mock-api-key")
    monkeypatch.setenv("GEMINI_MODEL", "mock-model")
    monkeypatch.setattr(cli, "RuleBasedFactExtractor", FakeRuleBasedExtractor)
    monkeypatch.setattr(cli, "GeminiFactExtractor", lambda: gemini)
    monkeypatch.setattr(cli, "ExtractionPipeline", CapturingExtractionPipeline)

    runtime = cli._build_runtime()
    extraction = runtime[0]

    assert extraction.kwargs["llm_extractor"] is gemini
    assert isinstance(extraction.kwargs["rule_based_extractor"], FakeRuleBasedExtractor)
    assert extraction.kwargs["embedding_generator"] is extraction.kwargs["rule_based_extractor"].embedding_generator
    assert database.initialized_with == 3


def test_cli_stops_after_successful_empty_extraction_without_later_stages(monkeypatch):
    import memorymesh.cli as cli

    database = FakeDatabase()
    monkeypatch.setattr(cli, "PostgresConnection", lambda: database)
    monkeypatch.setattr(cli, "EmbeddingGenerator", FakeEmbeddingGenerator)

    class FakeRuleBasedExtractor:
        def __init__(self, embedding_generator):
            self.embedding_generator = embedding_generator

    class FakeGeminiExtractor:
        pass

    class EmptyExtractionPipeline:
        def __init__(self, **_kwargs):
            self.calls = []

        def extract(self, text, source):
            self.calls.append((text, source))
            return ExtractionResult()

    class TrackingRetrievalPipeline(FakeRetrievalPipeline):
        instances = []

        def __init__(self, database):
            super().__init__(database)
            self.instances.append(self)

    FakeMemoryRepository.instances.clear()
    TrackingRetrievalPipeline.instances.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "mock-key")
    monkeypatch.setattr(cli, "GeminiFactExtractor", FakeGeminiExtractor)
    monkeypatch.setattr(cli, "RuleBasedFactExtractor", FakeRuleBasedExtractor)
    monkeypatch.setattr(cli, "ExtractionPipeline", EmptyExtractionPipeline)
    monkeypatch.setattr(cli, "RetrievalPipeline", TrackingRetrievalPipeline)
    monkeypatch.setattr(cli, "PostgresMemoryRepository", FakeMemoryRepository)
    answers = iter(["1", "No supported memory is stated.", "", "", "7"])
    messages = []

    status = main(input_fn=lambda _prompt: next(answers), output_fn=messages.append)

    assert status == 0
    assert TrackingRetrievalPipeline.instances[0].calls == 0
    assert FakeMemoryRepository.instances[0].calls == []
    assert any("later steps were not run" in message for message in messages)


def test_cli_displays_successful_gemini_request_and_validation_events():
    import logging
    import memorymesh.cli as cli

    class LoggingExtraction:
        def extract(self, _text, _source):
            logging.getLogger("memorymesh.extraction.gemini_fact_extractor").info(
                "Gemini API request started (model=test-model)"
            )
            logging.getLogger("memorymesh.extraction.gemini_fact_extractor").info(
                "Gemini API response received (model=test-model)"
            )
            logging.getLogger("memorymesh.extraction.pipeline").info(
                "Gemini extraction succeeded and passed validation (1 fact(s))"
            )
            return "result"

    messages = []
    result = cli._extract_with_status(LoggingExtraction(), "fact", object(), messages.append)

    assert result == "result"
    assert any("Gemini API: request started" in message for message in messages)
    assert "Gemini API: response received" in messages
    assert "Gemini extraction succeeded and passed validation (1 fact(s))" in messages


def test_cli_displays_gemini_failure_and_rule_fallback_events():
    import logging
    import memorymesh.cli as cli

    class LoggingFallback:
        def extract(self, _text, _source):
            pipeline_logger = logging.getLogger("memorymesh.extraction.pipeline")
            pipeline_logger.error("Gemini extraction failed: RuntimeError: 503 UNAVAILABLE")
            pipeline_logger.info("Rule-based fallback started")
            pipeline_logger.info("Rule-based fallback completed")
            return "fallback-result"

    messages = []
    result = cli._extract_with_status(LoggingFallback(), "fact", object(), messages.append)

    assert result == "fallback-result"
    assert any("Gemini extraction failed: RuntimeError: 503 UNAVAILABLE" in message for message in messages)
    assert "Rule-based fallback: started" in messages
    assert "Rule-based fallback: completed" in messages


def test_cli_displays_gemini_query_understanding_and_answer_generation_events():
    import logging
    import memorymesh.cli as cli

    def query_operation():
        logging.getLogger("memorymesh.query_retrieval.gemini_query_understander").info(
            "Gemini query-understanding request started (model=test-model)"
        )
        logging.getLogger("memorymesh.query_retrieval.gemini_query_understander").info(
            "Gemini query-understanding response received (model=test-model)"
        )
        logging.getLogger("memorymesh.query_retrieval.gemini_response_generator").info(
            "Gemini response-generation request started (model=test-model)"
        )
        logging.getLogger("memorymesh.query_retrieval.gemini_response_generator").info(
            "Gemini response-generation response received (model=test-model)"
        )
        return "answer"

    messages = []
    result = cli._run_with_gemini_status(query_operation, messages.append)

    assert result == "answer"
    assert "Gemini query understanding: request started" in messages
    assert "Gemini query understanding: response received" in messages
    assert "Gemini answer generation: request started" in messages
    assert "Gemini answer generation: response received" in messages


def test_cli_persists_uncertain_fact_for_review_without_retrieval_or_active_write(monkeypatch):
    import memorymesh.cli as cli

    database = FakeDatabase()
    monkeypatch.setattr(cli, "PostgresConnection", lambda: database)
    monkeypatch.setattr(cli, "EmbeddingGenerator", FakeEmbeddingGenerator)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    class ReviewExtractionPipeline:
        def __init__(self, **_kwargs):
            pass

        def extract(self, text, source):
            fact = ExtractedFact(
                memory_id="M-UNCERTAIN",
                text=text,
                subject="Server A",
                attribute="python_version",
                value="3.13",
                context={},
                valid_from=None,
                certainty=FactCertainty.UNCERTAIN,
                created_at=source.received_at,
                source_id=source.source_id,
            )
            return ExtractionResult(review_items=[
                ReviewItem(
                    text=text,
                    reason="Uncertain statement",
                    source_id=source.source_id,
                    fact_snapshot=fact,
                ),
                ReviewItem(
                    text="A raw sentence with no structured fact fields.",
                    reason="Could not extract a supported fact.",
                    source_id=source.source_id,
                ),
            ])

    class TrackingRetrievalPipeline(FakeRetrievalPipeline):
        instances = []

        def __init__(self, database):
            super().__init__(database)
            self.instances.append(self)

    class FakeRuleBasedExtractor:
        def __init__(self, embedding_generator):
            self.embedding_generator = embedding_generator

    FakeMemoryRepository.instances.clear()
    TrackingRetrievalPipeline.instances.clear()
    monkeypatch.setattr(cli, "ExtractionPipeline", ReviewExtractionPipeline)
    monkeypatch.setattr(cli, "RuleBasedFactExtractor", FakeRuleBasedExtractor)
    monkeypatch.setattr(cli, "RetrievalPipeline", TrackingRetrievalPipeline)
    monkeypatch.setattr(cli, "PostgresMemoryRepository", FakeMemoryRepository)
    answers = iter([
        "1", "Server A might use Python 3.13.", "direct_user", "", "5", "7",
    ])
    messages = []

    status = main(input_fn=lambda _prompt: next(answers), output_fn=messages.append)

    assert status == 0, messages
    repository = FakeMemoryRepository.instances[0]
    assert repository.calls == []
    assert len(repository.review_calls) == 2
    assert TrackingRetrievalPipeline.instances[0].calls == 0
    displayed = "\n".join(messages)
    assert "REVIEW REQUIRED · M-UNCERTAIN" in displayed
    assert "PENDING · M-UNCERTAIN" in displayed
    assert "Uncertain statement" in displayed
    assert "source=direct_user" in displayed
    assert "valid None → None" in displayed
    assert "A raw sentence with no structured fact fields." in displayed
    assert "No structured details were extractable" in displayed


def test_cli_lists_persisted_relationship_review_details(monkeypatch):
    import memorymesh.cli as cli
    from memorymesh.schemas.relationship import RelationshipClaim

    database = FakeDatabase()
    monkeypatch.setattr(cli, "PostgresConnection", lambda: database)
    monkeypatch.setattr(cli, "EmbeddingGenerator", FakeEmbeddingGenerator)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    class RelationshipReviewExtractor:
        def __init__(self, **_kwargs):
            pass

        def extract(self, text, source):
            claim = RelationshipClaim(
                text=text,
                source_entity="Service A",
                predicate="depends on",
                target_entity="Database X",
                context={"environment": "production"},
                valid_from="2026-12-01T00:00:00+00:00",
                valid_until=None,
                certainty=FactCertainty.UNCERTAIN,
            )
            return ExtractionResult(review_items=[ReviewItem(
                text=text,
                reason="Relationship needs confirmation.",
                source_id=source.source_id,
                relationship_snapshot=claim,
            )])

    class FakeRuleBasedExtractor:
        def __init__(self, embedding_generator):
            self.embedding_generator = embedding_generator

    monkeypatch.setattr(cli, "ExtractionPipeline", RelationshipReviewExtractor)
    monkeypatch.setattr(cli, "RuleBasedFactExtractor", FakeRuleBasedExtractor)
    monkeypatch.setattr(cli, "RetrievalPipeline", FakeRetrievalPipeline)
    monkeypatch.setattr(cli, "PostgresMemoryRepository", FakeMemoryRepository)
    FakeMemoryRepository.instances.clear()
    messages = []
    answers = iter([
        "1", "Service A might depend on Database X in production.", "direct_user", "", "5", "7",
    ])

    assert main(input_fn=lambda _prompt: next(answers), output_fn=messages.append) == 0

    displayed = "\n".join(messages)
    assert "REVIEW REQUIRED" in displayed
    assert "Service A -[depends on]-> Database X" in displayed
    assert "valid 2026-12-01T00:00:00+00:00 → None" in displayed
    assert "Relationship needs confirmation." in displayed


def test_gemini_environment_template_and_env_ignore_are_safe():
    from pathlib import Path

    root = Path(__file__).parents[1]
    ignored = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    env_lines = (root / ".env.example").read_text(encoding="utf-8").splitlines()
    gemini_lines = [line for line in env_lines if line.startswith("GEMINI_")]

    assert ".env" in ignored
    assert gemini_lines == ["GEMINI_API_KEY=", "GEMINI_MODEL=gemini-3.5-flash-lite"]


def test_cli_ask_command_uses_read_only_query_pipeline_without_source_prompts(monkeypatch):
    from types import SimpleNamespace
    import memorymesh.cli as cli
    from memorymesh.query_retrieval.schemas import QueryIntent, QueryResult, RetrievalQuery

    query = RetrievalQuery(
        original_question="What Python version does Server A use?",
        semantic_query="What Python version does Server A use?",
        entity="Server A", attribute="python_version", context=None,
        reference_time=__import__("datetime").datetime.fromisoformat("2026-12-08T00:00:00+00:00"),
        intent=QueryIntent.CURRENT,
    )
    result = QueryResult(query=query, candidates=[], answer="No matching stored facts.")

    class FakeQueryPipeline:
        def __init__(self):
            self.questions = []

        def answer(self, question):
            self.questions.append(question)
            return result

    fake_query = FakeQueryPipeline()
    monkeypatch.setattr(cli, "_build_runtime", lambda: (object(), object(), object(), object(), object(), object()))
    monkeypatch.setattr(cli, "_build_query_pipeline", lambda _runtime: fake_query)
    answers = iter(["2", "What Python version does Server A use?", "7"])
    prompts, messages = [], []

    status = main(input_fn=lambda prompt: prompts.append(prompt) or next(answers), output_fn=messages.append)

    assert status == 0
    assert fake_query.questions == ["What Python version does Server A use?"]
    assert len(prompts) == 3
    assert "Source type" not in " ".join(prompts)
    assert any("Memory answer" in message for message in messages)
    assert any("Answer: No matching stored facts." in message for message in messages)


def test_cli_menu_handles_invalid_choice_and_returns_to_dashboard(monkeypatch):
    import memorymesh.cli as cli

    database = FakeDatabase()
    monkeypatch.setattr(cli, "_build_runtime", lambda: (
        object(), type("Retrieval", (), {"database": database})(), object(), object(), object(), object()
    ))
    answers = iter(["x", "7"])
    messages = []

    assert main(input_fn=lambda _prompt: next(answers), output_fn=messages.append) == 0
    displayed = "\n".join(messages)
    assert "1. Add new information" in displayed
    assert "7. Exit" in displayed
    assert "Choose a number from 1 to 7." in displayed


def test_active_memory_browser_displays_database_validity_and_provenance():
    import memorymesh.cli as cli
    from datetime import datetime, timezone

    now = datetime(2026, 12, 8, tzinfo=timezone.utc)

    class Database:
        def fetch_all(self, query, _parameters):
            if "count(*) AS count FROM memories" in query:
                return [{"count": 1}]
            return [{
                "memory_id": "M_ACTIVE",
                "fact_kind": "property",
                "text": "Server A uses Python 3.12 in production.",
                "subject": "Server A",
                "attribute": "python_version",
                "value": "3.12",
                "context": {"environment": "production"},
                "valid_from": now,
                "valid_until": None,
                "source_id": "S_ACTIVE",
                "source_type": "direct_user",
                "source_ref": "chat/session-1",
                "trust_score": 0.95,
                "recorded_at": now,
            }]

    runtime = (None, type("Retrieval", (), {"database": Database()})())
    messages = []
    answers = iter(["0"])

    cli._show_active_memories(runtime, lambda _prompt: next(answers), messages.append)

    displayed = "\n".join(messages)
    assert "Server A · python_version = 3.12" in displayed
    assert 'context={"environment": "production"}' in displayed
    assert "valid 2026-12-08 00:00:00+00:00 → no known end" in displayed
    assert "source=direct_user chat/session-1" in displayed


def test_active_memory_browser_formats_stored_relationship_assertions():
    import memorymesh.cli as cli
    from datetime import datetime, timezone

    class Database:
        def fetch_all(self, query, _parameters):
            if "count(*) AS count FROM memories" in query:
                return [{"count": 1}]
            return [{
                "memory_id": "M_REL",
                "fact_kind": "relationship",
                "text": "Service A depends on Database B.",
                "subject": "Service A",
                "attribute": "depends on",
                "value": "Database B",
                "context": {"environment": "production"},
                "valid_from": datetime(2026, 12, 1, tzinfo=timezone.utc),
                "valid_until": None,
                "source_id": "S_REL",
                "source_type": "direct_user",
                "source_ref": "chat/relationship-1",
                "trust_score": 0.95,
                "recorded_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
                "relationship_predicate": "depends on",
                "relationship_source": "Service A",
                "relationship_target": "Database B",
            }]

    runtime = (None, type("Retrieval", (), {"database": Database()})())
    messages = []
    cli._show_active_memories(runtime, lambda _prompt: "0", messages.append)

    assert "Service A -[depends on]-> Database B" in "\n".join(messages)


def test_timeline_view_groups_actual_context_and_labels_history_without_merging():
    import memorymesh.cli as cli
    from datetime import datetime, timezone

    class Database:
        def fetch_all(self, _query, parameters):
            assert parameters == ("Server B", "python_version")
            return [
                {
                    "memory_id": "M_DEV", "text": "Server B uses Python 3.11 in development.",
                    "fact_kind": "property",
                    "subject": "Server B", "attribute": "python_version", "value": "3.11",
                    "context": {"environment": "development"},
                    "valid_from": datetime(2026, 1, 1, tzinfo=timezone.utc),
                    "valid_until": None, "expired_at": None,
                    "recorded_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
                    "source_id": "S_DEV", "source_type": "direct_user", "source_ref": None,
                    "trust_score": 0.95,
                },
                {
                    "memory_id": "M_PROD", "text": "Server B uses Python 3.12 in production.",
                    "fact_kind": "property",
                    "subject": "Server B", "attribute": "python_version", "value": "3.12",
                    "context": {"environment": "production"},
                    "valid_from": datetime(2026, 1, 1, tzinfo=timezone.utc),
                    "valid_until": datetime(2026, 2, 1, tzinfo=timezone.utc), "expired_at": None,
                    "recorded_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
                    "source_id": "S_PROD", "source_type": "third_party", "source_ref": "deploy/1",
                    "trust_score": 0.5,
                },
            ]

    runtime = (None, type("Retrieval", (), {"database": Database()})())
    messages = []
    answers = iter(["Server B", "python_version"])

    cli._show_timeline(runtime, lambda _prompt: next(answers), messages.append)

    displayed = "\n".join(messages)
    assert 'Context: {"environment": "development"}' in displayed
    assert 'Context: {"environment": "production"}' in displayed
    assert "3.11 — Currently valid" in displayed
    assert "3.12 — Historical" in displayed
    assert "overlapping periods are not merged" in displayed
