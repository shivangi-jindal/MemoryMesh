from datetime import datetime, timedelta, timezone
import logging

import pytest

from memorymesh.extraction.llm_fact_schema import LLMFact
from memorymesh.extraction.llm_extraction_schema import LLMExtractionBatch
from memorymesh.extraction.pipeline import ExtractionPipeline
from memorymesh.schemas.memory import ExtractionResult
from memorymesh.schemas.source import SourceRecord
from memorymesh.schemas.relationship import RelationshipClaim


REFERENCE = datetime(2026, 12, 7, 10, 30, tzinfo=timezone.utc)
INPUT = "Server A runs Python 3.12 in production. Server B uses PostgreSQL."


def _fact(
    text="Server A runs Python 3.12 in production.",
    subject="Server A",
    attribute="python_version",
    value="3.12",
    context=None,
    valid_from=None,
    valid_until=None,
    certainty="CONFIRMED",
):
    return LLMFact(
        text=text,
        subject=subject,
        attribute=attribute,
        value=value,
        context=context if context is not None else {"environment": "production"},
        valid_from=valid_from,
        valid_until=valid_until,
        certainty=certainty,
    )


def _relationship(
    text="Server A depends on Database B in production.",
    source_entity="Server A",
    predicate="depends on",
    target_entity="Database B",
    context=None,
    certainty="CONFIRMED",
):
    return RelationshipClaim(
        text=text,
        source_entity=source_entity,
        predicate=predicate,
        target_entity=target_entity,
        context=context if context is not None else {"environment": "production"},
        valid_from=None,
        valid_until=None,
        certainty=certainty,
    )


class FakeLLMExtractor:
    def __init__(self, facts=None, error=None, events=None):
        self.facts = facts
        self.error = error
        self.events = events if events is not None else []
        self.calls = []

    def extract(self, text, reference_timestamp):
        self.calls.append((text, reference_timestamp))
        self.events.append("llm")
        if self.error:
            raise self.error
        return self.facts


class FakeBatchLLMExtractor(FakeLLMExtractor):
    def __init__(self, batch=None, error=None, events=None):
        super().__init__(error=error, events=events)
        self.batch = batch or LLMExtractionBatch(facts=[])

    def extract_batch(self, text, reference_timestamp):
        self.calls.append((text, reference_timestamp))
        self.events.append("llm-batch")
        if self.error:
            raise self.error
        return self.batch


class FakeRuleBasedExtractor:
    def __init__(self, result=None):
        self.result = result or ExtractionResult()
        self.calls = []
        self.nlp = self.entities = self.attributes = self.context = object()
        self.temporal = self.normalizer = self.validator = object()
        self.embedding_generator = None

    def extract(self, text, source):
        self.calls.append((text, source))
        return self.result


class RecordingEmbedder:
    def __init__(self, events=None, error=None):
        self.inputs = []
        self.events = events if events is not None else []
        self.error = error

    def generate(self, text):
        self.inputs.append(text)
        self.events.append(f"embed:{text}")
        if self.error:
            raise self.error
        return [0.25, 0.75]


def _source():
    return SourceRecord(
        source_id="S-LLM",
        source_type="direct_user",
        received_at=datetime(2026, 12, 7, 16, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
    )


def _pipeline(facts=None, error=None, *, events=None, embedder=None, fallback=None):
    llm = FakeLLMExtractor(facts=facts, error=error, events=events)
    rule = fallback or FakeRuleBasedExtractor(ExtractionResult(review_items=[]))
    pipeline = ExtractionPipeline(
        llm_extractor=llm,
        rule_based_extractor=rule,
        embedding_generator=embedder,
    )
    return pipeline, llm, rule


def test_llm_success_creates_python_metadata_and_embeds_original_fact_text():
    source = _source()
    fact_text = "Server A runs Python 3.12 in production."
    embedder = RecordingEmbedder()
    pipeline, llm, fallback = _pipeline(facts=[_fact(text=fact_text)], embedder=embedder)

    result = pipeline.extract(INPUT, source)

    accepted = result.facts[0]
    assert len(result.facts) == 1
    assert accepted.fact.memory_id.startswith("M-")
    assert accepted.fact.source_id == source.source_id
    assert accepted.fact.created_at == source.received_at
    assert accepted.fact.expired_at is None
    assert accepted.fact.valid_from == source.received_at.isoformat()
    assert accepted.fact.valid_until is None
    assert accepted.fact.certainty.value == "CONFIRMED"
    assert accepted.embedding == [0.25, 0.75]
    assert embedder.inputs == [fact_text]
    assert llm.calls == [(INPUT, source.received_at)]
    assert fallback.calls == []


@pytest.mark.parametrize(
    ("environment", "context"),
    [
        ("production", {"environment": "production"}),
        ("development", {"environment": "development"}),
    ],
)
def test_llm_preserves_explicit_production_and_development_context(environment, context):
    text = f"Server A uses Python 3.12 in {environment}."
    fact = _fact(text=text, context=context)
    pipeline, _, fallback = _pipeline(facts=[fact], embedder=RecordingEmbedder())

    result = pipeline.extract(text, _source())

    assert result.facts[0].fact.context == context
    assert fallback.calls == []


def test_llm_preserves_empty_context_when_input_does_not_specify_scope():
    text = "Server A uses Python 3.12."
    fact = _fact(text=text, context={})
    pipeline, _, fallback = _pipeline(facts=[fact], embedder=RecordingEmbedder())

    result = pipeline.extract(text, _source())

    assert result.facts[0].fact.context == {}
    assert fallback.calls == []


def test_uncertain_future_llm_fact_preserves_details_without_receipt_time_or_embedding():
    text = "Server A might be upgraded to Python 3.13 on January 15, 2027."
    uncertain = _fact(
        text=text,
        value="3.13",
        context={},
        valid_from="2027-01-15T00:00:00Z",
        certainty="UNCERTAIN",
    )
    embedder = RecordingEmbedder()
    fallback = FakeRuleBasedExtractor()
    pipeline, llm, _ = _pipeline(facts=[uncertain], embedder=embedder, fallback=fallback)
    source = _source()

    result = pipeline.extract(text, source)

    assert result.facts == []
    assert len(result.review_items) == 1
    snapshot = result.review_items[0].fact_snapshot
    assert snapshot.text == text
    assert snapshot.value == "3.13"
    assert snapshot.certainty.value == "UNCERTAIN"
    assert snapshot.valid_from == "2027-01-15T00:00:00+00:00"
    assert snapshot.created_at == source.received_at
    assert result.review_items[0].source_id == source.source_id
    assert embedder.inputs == []
    assert fallback.calls == []
    assert len(llm.calls) == 1


def test_uncertain_present_llm_fact_keeps_unknown_start_and_is_not_embedded():
    text = "Server A might currently run Python 3.13."
    fact = _fact(text=text, value="3.13", context={}, certainty="CONFIRMED")
    embedder = RecordingEmbedder()
    pipeline, _, fallback = _pipeline(facts=[fact], embedder=embedder)
    source = _source()

    result = pipeline.extract(text, source)

    assert result.facts == []
    assert result.review_items[0].fact_snapshot.certainty.value == "UNCERTAIN"
    assert result.review_items[0].fact_snapshot.valid_from is None
    assert embedder.inputs == []
    assert fallback.calls == []


def test_llm_success_handles_multiple_facts_and_normalizes_explicit_timestamps():
    source = _source()
    first = _fact(valid_from="2026-12-01T08:00:00-05:00", valid_until="2026-12-10T00:00:00Z")
    second = _fact(
        text="Server B uses PostgreSQL.",
        subject="Server B",
        attribute="database",
        value="Postgres",
        context={},
        valid_from=None,
        valid_until=None,
    )
    embedder = RecordingEmbedder()
    pipeline, _, fallback = _pipeline(facts=[first, second], embedder=embedder)

    result = pipeline.extract(INPUT, source)

    assert len(result.facts) == 2
    assert result.facts[0].fact.valid_from == "2026-12-01T13:00:00+00:00"
    assert result.facts[0].fact.valid_until == "2026-12-10T00:00:00+00:00"
    assert result.facts[1].fact.valid_from == source.received_at.isoformat()
    assert result.facts[1].fact.value == "PostgreSQL"
    assert result.facts[1].fact.valid_until is None
    assert result.facts[0].fact.memory_id != result.facts[1].fact.memory_id
    assert all(item.fact.source_id == source.source_id for item in result.facts)
    assert all(item.fact.created_at == source.received_at for item in result.facts)
    assert embedder.inputs == [first.text, second.text]
    assert fallback.calls == []


def test_llm_historical_end_only_fact_keeps_null_start_and_routes_to_review():
    text = "Server A used Python 3.10 until December 5, 2026."
    fact = _fact(
        text=text,
        value="3.10",
        context={},
        valid_from=None,
        valid_until="2026-12-05",
    )
    embedder = RecordingEmbedder()
    pipeline, _, fallback = _pipeline(facts=[fact], embedder=embedder)
    source = _source()

    result = pipeline.extract(text, source)

    assert result.facts == []
    assert len(result.review_items) == 1
    snapshot = result.review_items[0].fact_snapshot
    assert snapshot.valid_from is None
    assert snapshot.valid_until == "2026-12-05T00:00:00+00:00"
    assert snapshot.created_at == source.received_at
    assert embedder.inputs == []
    assert fallback.calls == []


def test_llm_historical_start_and_end_are_not_overwritten():
    text = "Server A used Python 3.10 from December 1 until December 5, 2026."
    fact = _fact(
        text=text,
        value="3.10",
        context={},
        valid_from="2026-12-01",
        valid_until="2026-12-05",
    )
    pipeline, _, _ = _pipeline(facts=[fact], embedder=RecordingEmbedder())

    result = pipeline.extract(text, _source())

    assert result.facts[0].fact.valid_from == "2026-12-01T00:00:00+00:00"
    assert result.facts[0].fact.valid_until == "2026-12-05T00:00:00+00:00"


def test_valid_empty_llm_batch_is_success_without_fallback_or_embedding():
    fallback = FakeRuleBasedExtractor(ExtractionResult(review_items=[]))
    embedder = RecordingEmbedder()
    pipeline, llm, _ = _pipeline(facts=[], embedder=embedder, fallback=fallback)

    result = pipeline.extract(INPUT, _source())

    assert result.facts == []
    assert result.review_items == []
    assert llm.calls == [(INPUT, _source().received_at)]
    assert fallback.calls == []
    assert embedder.inputs == []


@pytest.mark.parametrize(
    ("facts", "error"),
    [
        (None, RuntimeError("API failed")),
        ([{"text": "invalid schema"}], None),
        ([_fact(attribute="made_up")], None),
        ([_fact(context={"datacenter": "west"})], None),
        ([_fact(text="A different sentence")], None),
        ([_fact(valid_from="not-a-date")], None),
        ([_fact(valid_from="2026-12-10", valid_until="2026-12-09")], None),
        ([
            _fact(),
            _fact(text="Server B uses PostgreSQL.", subject="Server B", attribute="database", value="Redis"),
        ], None),
    ],
    ids=["api-exception", "invalid-schema", "unsupported-attribute",
         "invalid-context", "unsupported-text", "invalid-date", "invalid-interval", "partial-invalid-batch"],
)
def test_invalid_llm_batch_falls_back_once_without_mixing(facts, error):
    source = _source()
    fallback_result = ExtractionResult(review_items=[])
    fallback = FakeRuleBasedExtractor(fallback_result)
    embedder = RecordingEmbedder()
    pipeline, llm, _ = _pipeline(facts=facts, error=error, embedder=embedder, fallback=fallback)

    result = pipeline.extract(INPUT, source)

    assert result is fallback_result
    assert len(llm.calls) == 1
    assert fallback.calls == [(INPUT, source)]
    assert embedder.inputs == []


def test_batch_validation_finishes_before_any_embedding_is_generated():
    source = _source()
    events = []
    embedder = RecordingEmbedder(events=events)
    pipeline, _, fallback = _pipeline(
        facts=[_fact(), _fact(attribute="unsupported")], events=events, embedder=embedder
    )

    pipeline.extract(INPUT, source)

    assert events == ["llm"]
    assert embedder.inputs == []
    assert len(fallback.calls) == 1


def test_whitespace_normalized_supporting_span_is_accepted():
    source = _source()
    llm_fact = _fact(text="Server   A runs\nPython 3.12 in production.")
    pipeline, _, fallback = _pipeline(facts=[llm_fact])

    result = pipeline.extract(INPUT, source)

    assert len(result.facts) == 1
    assert result.facts[0].fact.text == llm_fact.text
    assert fallback.calls == []


def test_missing_llm_configuration_uses_injected_rule_fallback(caplog):
    source = _source()
    fallback_result = ExtractionResult()
    fallback = FakeRuleBasedExtractor(fallback_result)
    pipeline = ExtractionPipeline(rule_based_extractor=fallback, llm_extractor=None)
    caplog.set_level(logging.INFO, logger="memorymesh.extraction.pipeline")

    result = pipeline.extract(INPUT, source)

    assert result is fallback_result
    assert fallback.calls == [(INPUT, source)]
    assert "LLM extractor is not configured; using rule-based extraction" in caplog.text
    assert "Rule-based fallback started" in caplog.text
    assert "Rule-based fallback completed" in caplog.text


def test_logs_gemini_failure_and_rule_fallback_without_secrets(monkeypatch, caplog):
    secret = "test-api-secret"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    error = RuntimeError(f"Gemini request failed: api_key={secret}")
    fallback_result = ExtractionResult()
    fallback = FakeRuleBasedExtractor(fallback_result)
    pipeline, _, _ = _pipeline(error=error, fallback=fallback)
    caplog.set_level(logging.INFO, logger="memorymesh.extraction.pipeline")

    result = pipeline.extract(INPUT, _source())

    assert result is fallback_result
    assert "Gemini extraction failed: RuntimeError: Gemini request failed: api_key=<redacted>" in caplog.text
    assert "Rule-based fallback started" in caplog.text
    assert "Rule-based fallback completed" in caplog.text
    assert secret not in caplog.text


def test_logs_success_only_after_llm_batch_passes_validation(caplog):
    pipeline, _, fallback = _pipeline(facts=[_fact()])
    caplog.set_level(logging.INFO, logger="memorymesh.extraction.pipeline")

    pipeline.extract(INPUT, _source())

    assert "Gemini extraction succeeded and passed validation (1 fact(s))" in caplog.text
    assert "fallback" not in caplog.text.lower()
    assert fallback.calls == []


def test_logs_validation_failure_before_starting_rule_fallback(caplog):
    fallback = FakeRuleBasedExtractor(ExtractionResult())
    pipeline, _, _ = _pipeline(facts=[_fact(attribute="unsupported")], fallback=fallback)
    caplog.set_level(logging.INFO, logger="memorymesh.extraction.pipeline")

    pipeline.extract(INPUT, _source())

    assert "Gemini extraction failed: ValueError: Unsupported LLM attribute: unsupported" in caplog.text
    assert "Rule-based fallback started" in caplog.text
    assert "Rule-based fallback completed" in caplog.text


def test_embedding_failure_propagates_without_rule_fallback():
    source = _source()
    error = RuntimeError("embedding failed")
    embedder = RecordingEmbedder(error=error)
    pipeline, _, fallback = _pipeline(facts=[_fact()], embedder=embedder)

    with pytest.raises(RuntimeError, match="embedding failed") as raised:
        pipeline.extract(INPUT, source)

    assert raised.value is error
    assert fallback.calls == []
    assert embedder.inputs == [_fact().text]


def test_relationship_only_llm_result_is_returned_without_embeddings_or_fallback():
    text = "Server A depends on Database B in production."
    batch = LLMExtractionBatch(facts=[], relationships=[_relationship(text=text)])
    llm = FakeBatchLLMExtractor(batch=batch)
    fallback = FakeRuleBasedExtractor()
    embedder = RecordingEmbedder()
    pipeline = ExtractionPipeline(llm_extractor=llm, rule_based_extractor=fallback, embedding_generator=embedder)

    result = pipeline.extract(text, _source())

    assert result.facts == []
    assert len(result.relationships) == 1
    assert result.relationships[0].model_copy(update={"valid_from": None}) == batch.relationships[0]
    assert result.review_items == []
    assert fallback.calls == []
    assert embedder.inputs == []
    assert len(llm.calls) == 1


def test_mixed_property_and_relationship_response_embeds_only_property_fact():
    property_text = "Server A runs Python 3.12."
    relation_text = "Server A depends on Database B in production."
    input_text = f"{property_text} {relation_text}"
    batch = LLMExtractionBatch(
        facts=[_fact(text=property_text, context={}, valid_from="2026-12-07")],
        relationships=[_relationship(text=relation_text)],
    )
    llm = FakeBatchLLMExtractor(batch=batch)
    embedder = RecordingEmbedder()
    fallback = FakeRuleBasedExtractor()
    pipeline = ExtractionPipeline(llm_extractor=llm, rule_based_extractor=fallback, embedding_generator=embedder)

    result = pipeline.extract(input_text, _source())

    assert len(result.facts) == 1
    assert len(result.relationships) == 1
    assert embedder.inputs == [property_text]
    assert fallback.calls == []


def test_multiple_relationship_claims_are_preserved_from_one_llm_batch():
    first = _relationship()
    second_text = "Database B connects to Cluster C."
    second = _relationship(
        text=second_text,
        source_entity="Database B",
        predicate="connects to",
        target_entity="Cluster C",
        context={},
    )
    llm = FakeBatchLLMExtractor(batch=LLMExtractionBatch(facts=[], relationships=[first, second]))
    fallback = FakeRuleBasedExtractor()
    pipeline = ExtractionPipeline(llm_extractor=llm, rule_based_extractor=fallback)

    result = pipeline.extract(f"{first.text} {second.text}", _source())

    assert [claim.predicate for claim in result.relationships] == ["depends on", "connects to"]
    assert fallback.calls == []


def test_uncertain_llm_relationship_is_routed_to_structured_review_not_active_relationships():
    uncertain = _relationship(certainty="UNCERTAIN")
    llm = FakeBatchLLMExtractor(
        batch=LLMExtractionBatch(facts=[], relationships=[uncertain])
    )
    fallback = FakeRuleBasedExtractor()
    embedder = RecordingEmbedder()
    pipeline = ExtractionPipeline(
        llm_extractor=llm,
        rule_based_extractor=fallback,
        embedding_generator=embedder,
    )

    result = pipeline.extract(uncertain.text, _source())

    assert result.relationships == []
    assert len(result.review_items) == 1
    assert result.review_items[0].relationship_snapshot == uncertain
    assert result.review_items[0].source_id == _source().source_id
    assert embedder.inputs == []
    assert fallback.calls == []


def test_confirmed_relationship_with_unknown_historical_start_is_review_only():
    text = "Service A depends on Database X until December 5, 2026."
    historical = _relationship(
        text=text,
        source_entity="Service A",
        target_entity="Database X",
        context={},
        certainty="CONFIRMED",
    ).model_copy(update={
        "valid_from": None,
        "valid_until": "2026-12-05T00:00:00+00:00",
    })
    llm = FakeBatchLLMExtractor(
        batch=LLMExtractionBatch(facts=[], relationships=[historical])
    )
    pipeline = ExtractionPipeline(llm_extractor=llm, rule_based_extractor=FakeRuleBasedExtractor())

    result = pipeline.extract(text, _source())

    assert result.relationships == []
    assert len(result.review_items) == 1
    assert result.review_items[0].relationship_snapshot.valid_from is None
    assert result.review_items[0].relationship_snapshot.valid_until == "2026-12-05T00:00:00+00:00"
    assert "validity start is unknown" in result.review_items[0].reason


def test_invalid_relationship_output_discards_entire_batch_and_uses_fallback():
    fact = _fact()
    invalid_relation = _relationship(predicate="manages")
    batch = LLMExtractionBatch(facts=[fact], relationships=[invalid_relation])
    fallback_result = ExtractionResult()
    fallback = FakeRuleBasedExtractor(fallback_result)
    embedder = RecordingEmbedder()
    pipeline = ExtractionPipeline(
        llm_extractor=FakeBatchLLMExtractor(batch=batch),
        rule_based_extractor=fallback,
        embedding_generator=embedder,
    )

    result = pipeline.extract("Server A runs Python 3.12. Server A depends on Database B in production.", _source())

    assert result is fallback_result
    assert fallback.calls
    assert embedder.inputs == []


def test_legacy_fact_only_extractor_remains_supported():
    pipeline, _, fallback = _pipeline(facts=[_fact()], embedder=RecordingEmbedder())

    result = pipeline.extract(INPUT, _source())

    assert len(result.facts) == 1
    assert result.relationships == []
    assert fallback.calls == []
