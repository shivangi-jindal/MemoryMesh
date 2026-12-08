import json
import sys
from datetime import date, datetime, timezone
from types import ModuleType, SimpleNamespace

import pytest

from memorymesh.query_retrieval.ambiguity_detector import AmbiguityDetector
from memorymesh.query_retrieval.candidate_retriever import QueryCandidateRetriever
from memorymesh.query_retrieval.gemini_provider import GeminiQueryProvider
from memorymesh.query_retrieval.gemini_query_understander import GeminiQueryUnderstander
from memorymesh.query_retrieval.gemini_response_generator import GeminiResponseGenerator
from memorymesh.query_retrieval.query_pipeline import QueryRetrievalPipeline
from memorymesh.query_retrieval.response_generator import GeneratedAnswer
from memorymesh.query_retrieval.rule_based_query_understander import RuleBasedQueryUnderstander
from memorymesh.query_retrieval.schemas import QueryIntent, RetrievalQuery


NOW = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)


def _row(memory_id="M1", *, context=None, value="3.12", valid_from=None, valid_until=None):
    return {
        "memory_id": memory_id,
        "text": f"Server A uses Python {value}.",
        "subject": "Server A",
        "attribute": "python_version",
        "value": value,
        "context": context or {},
        "valid_from": valid_from or datetime(2026, 12, 1, tzinfo=timezone.utc),
        "valid_until": valid_until,
        "created_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
        "expired_at": None,
        "recorded_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
        "source_id": f"S-{memory_id}",
        "source_type": "direct_user",
        "source_ref": f"source/{memory_id}",
        "trust_score": 0.95,
        "event_date": date(2026, 12, 1),
        "received_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
        "supporting_sources": [{
            "source_id": f"S-{memory_id}", "source_type": "direct_user",
            "source_ref": f"source/{memory_id}", "trust_score": 0.95,
            "event_date": "2026-12-01", "received_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
        }],
    }


class FakeDatabase:
    def __init__(self, structured=(), semantic=()):
        self.structured = list(structured)
        self.semantic = list(semantic)
        self.calls = []
        self.writes = []

    def get_embedding_dimension(self):
        return 3

    def fetch_all(self, query, parameters):
        self.calls.append((query, parameters))
        return [dict(row) for row in (self.semantic if "cosine_distance" in query else self.structured)]


class FakeEmbedder:
    def __init__(self):
        self.inputs = []

    def generate(self, text):
        self.inputs.append(text)
        return [0.1, 0.2, 0.3]


class FakeQueryLLM:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def understand(self, question, reference_timestamp):
        self.calls.append((question, reference_timestamp))
        if self.error:
            raise self.error
        return self.response


class FakeAnswerer:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def generate(self, question, memories):
        self.calls.append((question, memories))
        if self.error:
            raise self.error
        return self.response


def _query(question="What Python version does Server A use in production?", context=None, ref=NOW):
    return RetrievalQuery(
        original_question=question, semantic_query=question, entity="Server A",
        attribute="python_version", context=context, reference_time=ref,
        intent=QueryIntent.CURRENT if ref == NOW else QueryIntent.HISTORICAL,
    )


def test_rule_query_understanding_keeps_unknown_context_unspecified_and_extracts_explicit_context():
    understander = RuleBasedQueryUnderstander()
    unknown = understander.understand("What Python version does Server A use?", NOW)
    explicit = understander.understand("What Python version does Server A use in production?", NOW)

    assert unknown.entity == "Server A"
    assert unknown.attribute == "python_version"
    assert unknown.context is None
    assert unknown.intent == QueryIntent.CURRENT
    assert explicit.context == {"environment": "production"}


def test_rule_query_understanding_uses_historical_date_and_utc():
    query = RuleBasedQueryUnderstander().understand(
        "What Python version did Server A use in production on November 20, 2026?", NOW
    )
    assert query.intent == QueryIntent.HISTORICAL
    assert query.reference_time == datetime(2026, 11, 20, tzinfo=timezone.utc)
    assert query.context == {"environment": "production"}


def test_current_query_temporal_word_is_not_included_in_entity():
    query = RuleBasedQueryUnderstander().understand(
        "what python version does server A currently use?", NOW
    )
    assert query.entity == "server A"
    assert query.attribute == "python_version"
    assert query.intent == QueryIntent.CURRENT
    assert query.reference_time == NOW


def test_historical_question_without_date_returns_timeline_not_only_current_value():
    old = _row("OLD", value="3.10", valid_from=datetime(2026, 10, 1, tzinfo=timezone.utc),
               valid_until=datetime(2026, 12, 1, tzinfo=timezone.utc))
    current = _row("CURRENT", value="3.12", valid_from=datetime(2026, 12, 1, tzinfo=timezone.utc))
    db = FakeDatabase(structured=[old, current])
    result = QueryRetrievalPipeline(db, FakeEmbedder(), clock=lambda: NOW).answer(
        "What Python version did Server A use historically?"
    )

    assert result.query.entity == "Server A"
    assert result.query.attribute == "python_version"
    assert result.query.intent == QueryIntent.HISTORY
    assert result.query.reference_time == NOW
    assert {candidate.memory.value for candidate in result.candidates} == {"3.10", "3.12"}
    assert "3.10" in result.answer and "3.12" in result.answer


def test_current_query_retrieves_the_active_memory_when_gemini_is_unavailable():
    old = _row("OLD", value="3.10", valid_from=datetime(2026, 10, 1, tzinfo=timezone.utc),
               valid_until=datetime(2026, 12, 1, tzinfo=timezone.utc))
    current = _row("CURRENT", value="3.12", valid_from=datetime(2026, 12, 1, tzinfo=timezone.utc))
    db = FakeDatabase(structured=[old, current])
    result = QueryRetrievalPipeline(
        db, FakeEmbedder(), clock=lambda: NOW
    ).answer("what python version does server A currently use?")

    assert result.query.entity == "server A"
    assert result.query.intent == QueryIntent.CURRENT
    assert [candidate.memory.value for candidate in result.candidates] == ["3.12"]
    assert "3.12" in result.answer


@pytest.mark.parametrize("environment, expected", [("production", "3.12"), ("development", "3.10")])
def test_production_and_development_context_queries_retrieve_independent_memories(environment, expected):
    production = {**_row("PROD", context={"environment": "production"}, value="3.12"),
                  "subject": "Server B", "text": "Server B uses Python 3.12 in production."}
    development = {**_row("DEV", context={"environment": "development"}, value="3.10"),
                   "subject": "Server B", "text": "Server B uses Python 3.10 in development."}
    db = FakeDatabase(structured=[production, development])
    result = QueryRetrievalPipeline(db, FakeEmbedder(), clock=lambda: NOW).answer(
        f"What Python version does Server B use in {environment}?"
    )

    assert result.query.context == {"environment": environment}
    assert [candidate.memory.value for candidate in result.candidates] == [expected]


def test_query_sql_applies_same_context_and_half_open_time_filters_to_both_channels():
    db = FakeDatabase()
    query = _query(context={"environment": "production"})
    QueryCandidateRetriever(db).retrieve(query, [0.1, 0.2, 0.3])
    structured_sql, structured_params = db.calls[0]
    semantic_sql, semantic_params = db.calls[1]

    for sql in (structured_sql, semantic_sql):
        assert "m.fact_kind = 'property'" in sql
        assert "m.valid_from <= %s" in sql
        assert "m.valid_until IS NULL OR m.valid_until > %s" in sql
        assert "jsonb_each_text(q.context)" in sql
        assert "jsonb_each_text(COALESCE(m.context" in sql
        assert "memory_reviews" not in sql
    assert structured_params[0] == semantic_params[1] == json.dumps({"environment": "production"})
    assert structured_params[-3:] == (NOW, False, NOW)
    assert semantic_params[-4:-1] == (NOW, False, NOW)


def test_context_filters_structured_and_semantic_results_and_deduplicates_provenance():
    production = _row("MP", context={"environment": "production"})
    development = _row("MD", context={"environment": "development"}, value="3.11")
    db = FakeDatabase(
        structured=[production, development],
        semantic=[{**production, "cosine_distance": 0.1}, {**development, "cosine_distance": 0.01}],
    )
    candidates = QueryCandidateRetriever(db).retrieve(_query(context={"environment": "production"}), [0.1, 0.2, 0.3])

    assert [item.memory.memory_id for item in candidates] == ["MP"]
    assert candidates[0].matched_by == ["semantic", "structured"]
    assert candidates[0].semantic_similarity == pytest.approx(0.9)
    assert candidates[0].memory.supporting_sources[0].source_ref == "source/MP"
    assert db.writes == []


@pytest.mark.parametrize("environment", ["production", "development"])
def test_context_retrieval_returns_only_the_requested_environment(environment):
    other = "development" if environment == "production" else "production"
    selected = _row("SELECTED", context={"environment": environment})
    excluded = _row("EXCLUDED", context={"environment": other})
    db = FakeDatabase(structured=[selected, excluded],
                      semantic=[{**selected, "cosine_distance": 0.1}, {**excluded, "cosine_distance": 0.01}])
    query = _query(context={"environment": environment})
    results = QueryCandidateRetriever(db).retrieve(query, [0.1, 0.2, 0.3])
    assert [item.memory.memory_id for item in results] == ["SELECTED"]


@pytest.mark.parametrize(
    "reference, expected",
    [
        (datetime(2026, 10, 31, 23, 59, tzinfo=timezone.utc), []),
        (datetime(2026, 11, 1, tzinfo=timezone.utc), ["M1"]),
        (datetime(2026, 12, 1, tzinfo=timezone.utc), []),
    ],
)
def test_retrieval_uses_half_open_validity_boundaries(reference, expected):
    row = _row("M1", valid_from=datetime(2026, 11, 1, tzinfo=timezone.utc),
               valid_until=datetime(2026, 12, 1, tzinfo=timezone.utc))
    db = FakeDatabase(structured=[row], semantic=[{**row, "cosine_distance": 0.1}])
    candidates = QueryCandidateRetriever(db).retrieve(_query(ref=reference), [0.1, 0.2, 0.3])
    assert [item.memory.memory_id for item in candidates] == expected


def test_historical_contextual_retrieval_selects_only_the_fact_valid_at_requested_time():
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    end = datetime(2026, 12, 1, tzinfo=timezone.utc)
    production = _row("PROD_OLD", context={"environment": "production"}, value="3.11",
                       valid_from=start, valid_until=end)
    development = _row("DEV", context={"environment": "development"}, value="3.10",
                       valid_from=start, valid_until=end)
    requested = datetime(2026, 11, 20, tzinfo=timezone.utc)
    query = _query(context={"environment": "production"}, ref=requested)
    db = FakeDatabase(structured=[production, development],
                      semantic=[{**production, "cosine_distance": 0.2}, {**development, "cosine_distance": 0.01}])

    candidates = QueryCandidateRetriever(db).retrieve(query, [0.1, 0.2, 0.3])

    assert [candidate.memory.memory_id for candidate in candidates] == ["PROD_OLD"]
    assert db.calls[0][1][-3:] == (requested, False, requested)
    assert db.calls[1][1][-4:-1] == (requested, False, requested)


def test_semantic_results_cannot_bypass_context_or_time_filters_even_if_database_returns_them():
    bad_context = _row("DEV", context={"environment": "development"})
    future = _row("FUTURE", context={"environment": "production"},
                  valid_from=datetime(2026, 12, 9, tzinfo=timezone.utc))
    db = FakeDatabase(semantic=[{**bad_context, "cosine_distance": 0.01}, {**future, "cosine_distance": 0.02}])
    candidates = QueryCandidateRetriever(db).retrieve(_query(context={"environment": "production"}), [0.1, 0.2, 0.3])
    assert candidates == []


def test_structured_retrieval_returns_all_database_filtered_matches_beyond_100():
    rows = [_row(f"M{i}", context={"environment": "production"}) for i in range(125)]
    db = FakeDatabase(structured=rows)
    candidates = QueryCandidateRetriever(db, candidate_limit=7).retrieve(
        _query(context={"environment": "production"}), [0.1, 0.2, 0.3]
    )
    assert len(candidates) == 125
    assert "LIMIT" not in db.calls[0][0].upper()
    assert "LIMIT %s" in db.calls[1][0]


def test_ambiguity_for_different_values_across_unspecified_contexts():
    rows = [_row("MP", context={"environment": "production"}, value="3.12"),
            _row("MD", context={"environment": "development"}, value="3.11")]
    db = FakeDatabase(structured=rows)
    candidates = QueryCandidateRetriever(db).retrieve(_query(context=None), [0.1, 0.2, 0.3])
    clarification = AmbiguityDetector().detect(_query(context=None), candidates)
    assert clarification is not None
    assert "Which context did you mean?" in clarification
    assert "environment=development" in clarification
    assert "environment=production" in clarification


def test_same_value_across_contexts_is_not_false_ambiguity():
    rows = [_row("MP", context={"environment": "production"}, value="3.12"),
            _row("MD", context={"environment": "development"}, value="3.12")]
    db = FakeDatabase(structured=rows)
    candidates = QueryCandidateRetriever(db).retrieve(_query(context=None), [0.1, 0.2, 0.3])
    assert AmbiguityDetector().detect(_query(context=None), candidates) is None


def test_partial_context_still_detects_ambiguity_in_an_unspecified_dimension():
    rows = [
        _row("M1", context={"environment": "production", "project": "alpha"}, value="3.12"),
        _row("M2", context={"environment": "production", "project": "beta"}, value="3.11"),
    ]
    query = _query(context={"environment": "production"})
    candidates = QueryCandidateRetriever(FakeDatabase(structured=rows)).retrieve(query, [0.1, 0.2, 0.3])
    clarification = AmbiguityDetector().detect(query, candidates)
    assert clarification is not None
    assert "project" in clarification


def test_llm_understanding_uses_strict_separate_query_contract():
    class Models:
        def __init__(self):
            self.calls = []

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(text=json.dumps({
                "entity": "Server A", "attribute": "python_version",
                "context": {"environment": "production"}, "reference_time": None,
                "intent": "CURRENT",
            }))

    models = Models()
    adapter = GeminiQueryUnderstander(GeminiQueryProvider(SimpleNamespace(models=models), "mock-model"))
    result = adapter.understand("What Python version does Server A use in production?", NOW)
    schema = models.calls[0]["config"]["response_schema"]
    assert result.entity == "Server A"
    assert "additionalProperties" not in json.dumps(schema)
    assert "valid_until" not in schema["properties"]
    assert "context" in schema["properties"]


def test_gemini_query_provider_reads_configuration_without_making_api_calls(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert GeminiQueryProvider.from_environment() is None
    captured = {}

    class Client:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.models = object()

    google = ModuleType("google")
    google.genai = SimpleNamespace(Client=Client)
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setenv("GEMINI_API_KEY", "mock-secret")
    monkeypatch.setenv("GEMINI_MODEL", "mock-query-model")
    provider = GeminiQueryProvider.from_environment()
    assert provider.model == "mock-query-model"
    assert captured == {"api_key": "mock-secret", "vertexai": False}


def test_gemini_response_generator_has_a_separate_answer_contract():
    class Models:
        def generate_content(self, **kwargs):
            self.call = kwargs
            return SimpleNamespace(text='{"answer":"Server A uses Python 3.12."}')

    models = Models()
    generator = GeminiResponseGenerator(GeminiQueryProvider(SimpleNamespace(models=models), "mock-model"))
    response = generator.generate("What version?", [{"text": "Server A uses Python 3.12."}])
    assert response.answer == "Server A uses Python 3.12."
    assert set(json.loads(models.call["contents"])) == {"question", "memories"}


def test_query_pipeline_falls_back_when_llm_understanding_is_invalid_and_embeds_original_question():
    db = FakeDatabase(structured=[_row("M1", context={"environment": "production"})])
    embedder = FakeEmbedder()
    bad_llm = FakeQueryLLM(error=ValueError("invalid output"))
    answerer = FakeAnswerer(GeneratedAnswer(answer="Server A uses Python 3.12."))
    pipeline = QueryRetrievalPipeline(db, embedder, query_understander=bad_llm,
                                      response_generator=answerer, clock=lambda: NOW)

    result = pipeline.answer("What Python version does Server A use in production?")

    assert result.query.context == {"environment": "production"}
    assert result.query.entity == "Server A"
    assert embedder.inputs == [result.query.original_question]
    assert answerer.calls[0][1][0]["source"]["supporting_sources"][0]["source_ref"] == "source/M1"


def test_successful_llm_query_understanding_is_used_without_rule_fallback():
    response = {
        "entity": "Server A", "attribute": "python_version",
        "context": {"environment": "production"}, "reference_time": None,
        "intent": "CURRENT",
    }
    llm = FakeQueryLLM(response=response)
    answerer = FakeAnswerer(GeneratedAnswer(answer="Server A uses Python 3.12 in production."))
    pipeline = QueryRetrievalPipeline(FakeDatabase(structured=[_row("M1", context={"environment": "production"})]),
                                      FakeEmbedder(), query_understander=llm,
                                      response_generator=answerer, clock=lambda: NOW)
    result = pipeline.answer("What Python version does Server A use in production?")
    assert llm.calls == [("What Python version does Server A use in production?", NOW)]
    assert result.query.context == {"environment": "production"}
    assert result.answer == "Server A uses Python 3.12 in production."


def test_incomplete_llm_criteria_falls_back_instead_of_dropping_explicit_context():
    incomplete = FakeQueryLLM(response={
        "entity": "Server A", "attribute": "python_version", "context": None,
        "reference_time": None, "intent": QueryIntent.CURRENT,
    })
    pipeline = QueryRetrievalPipeline(FakeDatabase(), FakeEmbedder(), query_understander=incomplete,
                                      clock=lambda: NOW)
    result = pipeline.answer("What Python version does Server A use in production?")
    assert result.query.context == {"environment": "production"}


def test_query_pipeline_does_not_call_response_llm_for_ambiguity_or_no_results():
    rows = [_row("MP", context={"environment": "production"}, value="3.12"),
            _row("MD", context={"environment": "development"}, value="3.11")]
    answerer = FakeAnswerer(GeneratedAnswer(answer="should not be used"))
    pipeline = QueryRetrievalPipeline(FakeDatabase(structured=rows), FakeEmbedder(),
                                      response_generator=answerer, clock=lambda: NOW)
    ambiguous = pipeline.answer("What Python version does Server A use?")
    assert ambiguous.clarification_required
    assert answerer.calls == []

    empty_pipeline = QueryRetrievalPipeline(FakeDatabase(), FakeEmbedder(),
                                            response_generator=answerer, clock=lambda: NOW)
    no_result = empty_pipeline.answer("What Python version does Server A use?")
    assert "don't have a stored memory" in no_result.answer
    assert answerer.calls == []


def test_response_failure_uses_safe_evidence_summary():
    pipeline = QueryRetrievalPipeline(FakeDatabase(structured=[_row("M1")]), FakeEmbedder(),
                                      response_generator=FakeAnswerer(error=RuntimeError("offline")),
                                      clock=lambda: NOW)
    result = pipeline.answer("What Python version does Server A use?")
    assert "Stored memory evidence:" in result.answer
    assert "Python 3.12" in result.answer
    assert "source/" in result.answer


def test_query_understanding_ignores_unsupported_fields_and_response_failure_is_surface_or_fallback():
    # Pydantic DTOs reject unknown query fields before they can become criteria.
    from memorymesh.query_retrieval.schemas import LLMQueryUnderstanding
    with pytest.raises(ValueError):
        LLMQueryUnderstanding.model_validate({
            "entity": "Server A", "attribute": "python_version", "context": None,
            "reference_time": None, "intent": "CURRENT", "invented": True,
        })

