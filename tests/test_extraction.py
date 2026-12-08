from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from memorymesh.extraction.attribute_extractor import AttributeExtractor
from memorymesh.extraction.entity_extractor import EntityExtractor
from memorymesh.extraction.normalizer import Normalizer
from memorymesh.extraction.pipeline import ExtractionPipeline
from memorymesh.extraction.rule_based_extractor import RuleBasedFactExtractor
from memorymesh.extraction.temporal_extractor import TemporalExtractor
from memorymesh.extraction.llm_fact_schema import LLMFact
from memorymesh.schemas.memory import ExtractedFact, FactCertainty
from memorymesh.schemas.relationship import RelationshipClaim
from memorymesh.schemas.source import SourceRecord


def test_attribute_extractor_handles_multiple_facts():
    found = AttributeExtractor().extract("Server A runs Python 3.12 and has 16 GB RAM.")
    assert [(f.attribute, f.value) for f in found] == [("python_version", "3.12"), ("memory", "16 GB")]


def test_database_migration_selects_destination():
    found = AttributeExtractor().extract("We migrated billing-service from MySQL to PostgreSQL.")
    assert [(f.attribute, f.value) for f in found] == [("database", "PostgreSQL")]


def test_hyphenated_entity_is_recognized():
    assert EntityExtractor().extract("billing-service runs Python 3.12") == "billing-service"


def test_entity_extractor_retains_legacy_single_result_and_can_find_multiple_mentions():
    extractor = EntityExtractor()
    sentence = "Server A depends on Database B."

    assert extractor.extract(sentence) == "Server A"
    assert [item[0] for item in extractor.extract_mentions(sentence)] == ["Server A", "Database B"]


def test_normalization_preserves_known_aliases():
    assert Normalizer().normalize("Postgres") == "PostgreSQL"


def test_future_plan_with_relative_effective_date_preserves_that_date():
    timestamp = TemporalExtractor().extract_valid_from("We will upgrade next week", "2026-12-05")
    assert timestamp is not None
    assert timestamp != "2026-12-05T00:00:00+00:00"


def test_future_plan_without_effective_date_has_unknown_validity_start():
    assert TemporalExtractor().extract_valid_from("We will upgrade the service", "2026-12-05") is None


def test_future_plan_with_explicit_effective_date_preserves_future_timestamp():
    timestamp = TemporalExtractor().extract_valid_from(
        "Server A will migrate to PostgreSQL on December 15, 2026.", REFERENCE
    )
    assert timestamp == "2026-12-15T00:00:00+00:00"


REFERENCE = datetime(2026, 12, 6, 10, tzinfo=timezone.utc)


def test_present_tense_fact_uses_episode_reference_timestamp():
    timestamp = TemporalExtractor().extract_valid_from(
        "Our production Server A uses Python 3.12.", REFERENCE
    )
    assert timestamp == "2026-12-06T10:00:00+00:00"


def test_explicit_historical_start_date_is_preserved():
    timestamp = TemporalExtractor().extract_valid_from(
        "Server A switched to Python 3.12 on December 1, 2026.", REFERENCE
    )
    assert timestamp == "2026-12-01T00:00:00+00:00"


def test_explicit_start_time_is_preserved_and_timezone_aware():
    timestamp = TemporalExtractor().extract_valid_from(
        "Server A switched to Python 3.12 on December 1, 2026 at 8:45 AM.",
        REFERENCE,
    )
    assert timestamp == "2026-12-01T08:45:00+00:00"


def test_historical_end_date_does_not_invent_start_date_from_receipt_time():
    extractor = TemporalExtractor()
    text = "PostgreSQL was used until December 5, 2026."
    assert extractor.extract_valid_from(text, REFERENCE) is None
    assert extractor.extract_valid_until(text, REFERENCE) == "2026-12-05T00:00:00+00:00"


def test_present_fact_with_future_end_keeps_receipt_timestamp_fallback():
    extractor = TemporalExtractor()
    text = "PostgreSQL is used until December 10, 2026."

    assert extractor.extract_valid_from(text, REFERENCE) == REFERENCE.isoformat()
    assert extractor.extract_valid_until(text, REFERENCE) == "2026-12-10T00:00:00+00:00"


def test_explicit_start_and_end_dates_are_assigned_to_the_correct_bounds():
    extractor = TemporalExtractor()
    text = "Server A used PostgreSQL from December 1 until December 5, 2026."
    assert extractor.extract_valid_from(text, REFERENCE) == "2026-12-01T00:00:00+00:00"
    assert extractor.extract_valid_until(text, REFERENCE) == "2026-12-05T00:00:00+00:00"


def test_missing_reference_timestamp_does_not_invent_a_start_time():
    assert TemporalExtractor().extract_valid_from(
        "Our production database is PostgreSQL.", None
    ) is None


def test_source_reference_timestamp_is_normalized_to_utc_and_reused_for_event_date():
    source = SourceRecord(
        source_type="direct_user",
        received_at=datetime(2026, 12, 6, 15, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))),
    )
    assert source.received_at == REFERENCE
    assert source.event_date == "2026-12-06"


def test_extraction_pipeline_uses_same_reference_for_fact_validity():
    class OneSentenceNlp:
        @staticmethod
        def process(text):
            return [SimpleNamespace(text=text)]

    class FixedEmbedder:
        model_name = "test-model"

        @staticmethod
        def generate(_text):
            return [0.1, 0.2]

    source = SourceRecord(source_id="S-EPISODE", source_type="direct_user", received_at=REFERENCE)
    text = "Server A uses Python 3.12."
    result = ExtractionPipeline(nlp=OneSentenceNlp(), embedding_generator=FixedEmbedder()).extract(text, source)
    assert result.facts[0].fact.valid_from == REFERENCE.isoformat()
    assert result.facts[0].fact.valid_until is None
    assert result.facts[0].fact.created_at == REFERENCE
    assert result.facts[0].fact.expired_at is None


def test_rule_based_evidence_review_keeps_the_structured_fact_snapshot(monkeypatch):
    from memorymesh.extraction import rule_based_extractor as rule_module
    from memorymesh.schemas.memory import ReviewItem

    class OneSentenceNlp:
        @staticmethod
        def process(text):
            return [SimpleNamespace(text=text)]

    class RejectingValidator:
        def validate(self, fact):
            return ReviewItem(
                text=fact.text,
                reason="Evidence needs review.",
                source_id=fact.source_id,
            )

    class NoEmbedding:
        @staticmethod
        def generate(_text):
            raise AssertionError("review facts must not be embedded")

    monkeypatch.setattr(rule_module, "FactValidator", RejectingValidator)
    source = SourceRecord(source_id="S_REVIEW_FACT", source_type="direct_user", received_at=REFERENCE)
    extractor = RuleBasedFactExtractor(nlp=OneSentenceNlp(), embedding_generator=NoEmbedding())

    result = extractor.extract("Server A uses Python 3.12.", source)

    assert result.facts == []
    assert result.review_items[0].fact_snapshot is not None
    assert result.review_items[0].fact_snapshot.text == "Server A uses Python 3.12."
    assert result.review_items[0].fact_snapshot.value == "3.12"


def test_extraction_pipeline_delegates_to_rule_based_component(monkeypatch):
    import memorymesh.extraction.pipeline as pipeline_module

    expected = object()
    calls = []

    class FakeRuleBasedExtractor:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))
            self.nlp = kwargs["nlp"]
            self.entities = self.attributes = self.context = object()
            self.temporal = self.normalizer = self.validator = object()
            self.embedding_generator = kwargs["embedding_generator"]

        def extract(self, text, source):
            calls.append(("extract", text, source))
            return expected

    monkeypatch.setattr(pipeline_module, "RuleBasedFactExtractor", FakeRuleBasedExtractor)
    nlp = object()
    embedder = object()
    pipeline = ExtractionPipeline(known_entities={"Server A": []}, embedding_generator=embedder, nlp=nlp)
    source = SourceRecord(source_id="S-DELEGATE", source_type="direct_user", received_at=REFERENCE)

    result = pipeline.extract("Server A uses Python 3.12.", source)

    assert result is expected
    assert calls == [
        ("init", {"known_entities": {"Server A": []}, "embedding_generator": embedder, "nlp": nlp}),
        ("extract", "Server A uses Python 3.12.", source),
    ]


def test_gemini_503_uses_rule_fallback_and_preserves_explicit_development_context():
    class OneSentenceNlp:
        @staticmethod
        def process(text):
            return [SimpleNamespace(text=text)]

    class FailingGemini:
        @staticmethod
        def extract_batch(_text, _reference_timestamp):
            raise RuntimeError("503 UNAVAILABLE")

    class Embedder:
        @staticmethod
        def generate(_text):
            return [0.0] * 384

    source = SourceRecord(source_id="S-FALLBACK-CONTEXT", source_type="direct_user", received_at=REFERENCE)
    rules = RuleBasedFactExtractor(nlp=OneSentenceNlp(), embedding_generator=Embedder())
    pipeline = ExtractionPipeline(llm_extractor=FailingGemini(), rule_based_extractor=rules)

    result = pipeline.extract("server B uses python 3.10 in development.", source)

    assert len(result.facts) == 1
    fact = result.facts[0].fact
    assert fact.subject.casefold() == "server b"
    assert fact.attribute == "python_version"
    assert fact.value == "3.10"
    assert fact.context == {"environment": "development"}


def test_rule_fallback_extracts_only_a_syntactically_clear_relationship():
    sentence = "Server A depends on Database B."

    class Token:
        def __init__(self, text, idx, i, dep, pos="NOUN", lemma=None, head=None):
            self.text = text
            self.idx = idx
            self.i = i
            self.dep_ = dep
            self.pos_ = pos
            self.lemma_ = lemma or text.casefold()
            self.head = head or self

    server = Token("Server", 0, 0, "compound")
    a = Token("A", 7, 1, "nsubj")
    depends = Token("depends", 9, 2, "ROOT", "VERB", "depend")
    on = Token("on", 17, 3, "prep")
    database = Token("Database", 20, 4, "compound")
    b = Token("B", 29, 5, "pobj")
    server.head = a
    a.head = depends
    on.head = depends
    database.head = b
    b.head = on
    doc = [server, a, depends, on, database, b]

    class OneSentenceNlp:
        @staticmethod
        def process(_text):
            return [SimpleNamespace(text=sentence, doc=doc)]

    source = SourceRecord(source_id="S-RELATION", source_type="direct_user", received_at=REFERENCE)
    result = RuleBasedFactExtractor(nlp=OneSentenceNlp()).extract(sentence, source)

    assert len(result.relationships) == 1
    relation = result.relationships[0]
    assert relation.text == sentence
    assert relation.source_entity == "Server A"
    assert relation.predicate == "depends on"
    assert relation.target_entity == "Database B"
    assert relation.valid_from == REFERENCE.isoformat()
    assert result.facts == []
    assert result.review_items == []


def test_rule_fallback_routes_ambiguous_relationship_to_review_without_guessing():
    sentence = "Server A and Database B are mentioned together."

    class OneSentenceNlp:
        @staticmethod
        def process(_text):
            return [SimpleNamespace(text=sentence)]

    source = SourceRecord(source_id="S-AMBIGUOUS-REL", source_type="direct_user", received_at=REFERENCE)
    result = RuleBasedFactExtractor(nlp=OneSentenceNlp()).extract(sentence, source)

    assert result.relationships == []
    assert result.facts == []
    assert any("direction could not be determined" in item.reason for item in result.review_items)


def test_rule_fallback_routes_uncertain_relationship_to_review_snapshot():
    sentence = "Server A might depend on Database B."

    class Token:
        def __init__(self, text, idx, i, dep, pos="NOUN", lemma=None, head=None):
            self.text, self.idx, self.i = text, idx, i
            self.dep_, self.pos_, self.lemma_ = dep, pos, lemma or text.casefold()
            self.head = head or self

    server = Token("Server", 0, 0, "nsubj")
    a = Token("A", 7, 1, "compound")
    might = Token("might", 9, 2, "aux", "AUX", "may")
    depend = Token("depend", 15, 3, "ROOT", "VERB", "depend")
    on = Token("on", 22, 4, "prep")
    database = Token("Database", 25, 5, "pobj")
    b = Token("B", 34, 6, "compound")
    server.head = depend
    a.head = server
    might.head = depend
    on.head = depend
    database.head = depend
    b.head = database
    doc = [server, a, might, depend, on, database, b]

    class OneSentenceNlp:
        @staticmethod
        def process(_text):
            return [SimpleNamespace(text=sentence, doc=doc)]

    source = SourceRecord(source_id="S-UNCERTAIN-REL", source_type="direct_user", received_at=REFERENCE)
    result = RuleBasedFactExtractor(nlp=OneSentenceNlp()).extract(sentence, source)

    assert result.relationships == []
    assert result.review_items[0].relationship_snapshot is not None
    assert result.review_items[0].relationship_snapshot.certainty == "UNCERTAIN"


def test_rule_fallback_preserves_invalid_relationship_interval_in_review_snapshot(monkeypatch):
    from memorymesh.extraction import rule_based_extractor as rule_module

    claim = RelationshipClaim(
        text="Server A depends on Database B.",
        source_entity="Server A",
        predicate="depends on",
        target_entity="Database B",
        context={},
        valid_from="2026-12-10T00:00:00+00:00",
        valid_until="2026-12-05T00:00:00+00:00",
        certainty=FactCertainty.CONFIRMED,
    )

    class FakeRelationshipExtractor:
        def __init__(self, _entities):
            pass

        def extract(self, *_args):
            return claim, "The relationship validity end precedes its start and requires review."

    class OneSentenceNlp:
        @staticmethod
        def process(_text):
            return [SimpleNamespace(text=claim.text)]

    monkeypatch.setattr(rule_module, "RelationshipClaimExtractor", FakeRelationshipExtractor)
    source = SourceRecord(source_id="S-INVALID-REL", source_type="direct_user", received_at=REFERENCE)

    result = RuleBasedFactExtractor(nlp=OneSentenceNlp()).extract(claim.text, source)

    assert result.relationships == []
    assert len(result.review_items) == 1
    assert result.review_items[0].relationship_snapshot == claim
    assert "validity end precedes" in result.review_items[0].reason


def test_rule_based_extractor_preserves_system_metadata_and_embedding_text():
    class OneSentenceNlp:
        @staticmethod
        def process(text):
            return [SimpleNamespace(text=text)]

    class RecordingEmbedder:
        def __init__(self):
            self.inputs = []

        def generate(self, text):
            self.inputs.append(text)
            return [0.1, 0.2]

    source = SourceRecord(source_id="S-RULE", source_type="direct_user", received_at=REFERENCE)
    embedder = RecordingEmbedder()
    text = "Server A uses Python 3.12."

    result = RuleBasedFactExtractor(nlp=OneSentenceNlp(), embedding_generator=embedder).extract(text, source)

    fact = result.facts[0].fact
    assert fact.memory_id.startswith("M-")
    assert fact.source_id == source.source_id
    assert fact.created_at == source.received_at
    assert fact.expired_at is None
    assert fact.valid_from == source.received_at.isoformat()
    assert embedder.inputs == [fact.text]
    assert result.facts[0].embedding == [0.1, 0.2]


def test_undated_future_plan_is_reviewed_without_embedding_or_active_fact():
    class OneSentenceNlp:
        @staticmethod
        def process(_text):
            return [SimpleNamespace(text="Server A will migrate to PostgreSQL.")]

    class RecordingEmbedder:
        def __init__(self):
            self.inputs = []

        def generate(self, text):
            self.inputs.append(text)
            return [0.1, 0.2]

    source = SourceRecord(source_id="S-FUTURE", source_type="direct_user", received_at=REFERENCE)
    embedder = RecordingEmbedder()

    result = RuleBasedFactExtractor(nlp=OneSentenceNlp(), embedding_generator=embedder).extract(
        "Server A will migrate to PostgreSQL.", source
    )

    assert result.facts == []
    assert len(result.review_items) == 1
    assert "Validity start is unknown" in result.review_items[0].reason
    assert embedder.inputs == []


def test_rule_fallback_routes_uncertain_present_claim_to_review_without_start_or_embedding():
    class OneSentenceNlp:
        @staticmethod
        def process(text):
            return [SimpleNamespace(text=text)]

    class RecordingEmbedder:
        def __init__(self):
            self.inputs = []

        def generate(self, text):
            self.inputs.append(text)
            return [0.1, 0.2]

    source = SourceRecord(source_id="S-UNCERTAIN", source_type="direct_user", received_at=REFERENCE)
    text = "Server A might use Python 3.13 in production."
    embedder = RecordingEmbedder()

    result = RuleBasedFactExtractor(nlp=OneSentenceNlp(), embedding_generator=embedder).extract(text, source)

    assert result.facts == []
    assert len(result.review_items) == 1
    snapshot = result.review_items[0].fact_snapshot
    assert snapshot is not None
    assert snapshot.certainty.value == "UNCERTAIN"
    assert snapshot.valid_from is None
    assert snapshot.created_at == source.received_at
    assert snapshot.source_id == source.source_id
    assert embedder.inputs == []


def test_rule_fallback_preserves_explicit_future_date_on_uncertain_plan():
    class OneSentenceNlp:
        @staticmethod
        def process(text):
            return [SimpleNamespace(text=text)]

    class RecordingEmbedder:
        def __init__(self):
            self.inputs = []

        def generate(self, text):
            self.inputs.append(text)
            return [0.1, 0.2]

    source = SourceRecord(source_id="S-UNCERTAIN-FUTURE", source_type="direct_user", received_at=REFERENCE)
    text = "Server A might be upgraded to Python 3.13 on January 15, 2027."
    embedder = RecordingEmbedder()
    result = RuleBasedFactExtractor(nlp=OneSentenceNlp(), embedding_generator=embedder).extract(text, source)

    assert result.facts == []
    fact = result.review_items[0].fact_snapshot
    assert fact.certainty.value == "UNCERTAIN"
    assert fact.valid_from == "2027-01-15T00:00:00+00:00"
    assert fact.value == "3.13"
    assert embedder.inputs == []


def test_llm_fact_schema_requires_eight_fields_and_allows_nullable_dates():
    payload = {
        "text": "Server A runs Python 3.12.",
        "subject": "Server A",
        "attribute": "python_version",
        "value": "3.12",
        "context": {},
        "valid_from": None,
        "valid_until": None,
        "certainty": "CONFIRMED",
    }

    fact = LLMFact.model_validate(payload)

    assert set(fact.model_fields_set) == {
        "text", "subject", "attribute", "value", "context", "valid_from", "valid_until", "certainty"
    }
    assert fact.valid_from is None and fact.valid_until is None
    with pytest.raises(ValueError):
        LLMFact.model_validate({key: value for key, value in payload.items() if key != "context"})
    with pytest.raises(ValueError):
        LLMFact.model_validate({**payload, "memory_id": "M-LLM"})
    with pytest.raises(ValueError):
        LLMFact.model_validate({**payload, "valid_from": 123})


def test_llm_fact_schema_requires_nonnullable_fields():
    payload = {
        "text": "Server A runs Python 3.12.",
        "subject": "Server A",
        "attribute": "python_version",
        "value": "3.12",
        "context": {},
        "valid_from": None,
        "valid_until": None,
        "certainty": "CONFIRMED",
    }
    for field in ("text", "subject", "attribute", "value", "context"):
        with pytest.raises(ValueError):
            LLMFact.model_validate({**payload, field: None})
    with pytest.raises(ValueError):
        LLMFact.model_validate({key: value for key, value in payload.items() if key != "certainty"})


def test_historical_end_date_without_start_is_preserved_and_not_started_at_receipt():
    class OneSentenceNlp:
        @staticmethod
        def process(text):
            return [SimpleNamespace(text=text)]

    source = SourceRecord(source_id="S-END", source_type="direct_user", received_at=REFERENCE)
    text = "Server A ran Python 3.12 until December 5, 2026."
    class RecordingEmbedder:
        def __init__(self):
            self.inputs = []

        def generate(self, fact_text):
            self.inputs.append(fact_text)
            return [0.1, 0.2]

    embedder = RecordingEmbedder()
    result = ExtractionPipeline(nlp=OneSentenceNlp(), embedding_generator=embedder).extract(text, source)

    assert result.facts == []
    assert len(result.review_items) == 1
    fact = result.review_items[0].fact_snapshot
    assert fact is not None
    assert fact.valid_from is None
    assert fact.valid_until == "2026-12-05T00:00:00+00:00"
    assert fact.created_at == source.received_at
    assert embedder.inputs == []


def test_historical_fact_with_both_start_and_end_dates_is_preserved():
    extractor = TemporalExtractor()
    text = "Server A used Python 3.10 from December 1, 2026 until December 5, 2026."

    assert extractor.extract_valid_from(text, REFERENCE) == "2026-12-01T00:00:00+00:00"
    assert extractor.extract_valid_until(text, REFERENCE) == "2026-12-05T00:00:00+00:00"


def test_historical_fact_with_explicit_start_date_keeps_that_start():
    extractor = TemporalExtractor()
    text = "Server A used Python 3.10 since November 20, 2026 and until December 5, 2026."

    assert extractor.extract_valid_from(text, REFERENCE) == "2026-11-20T00:00:00+00:00"
    assert extractor.extract_valid_until(text, REFERENCE) == "2026-12-05T00:00:00+00:00"


def test_historical_end_only_fact_does_not_create_reversed_validity_interval():
    extractor = TemporalExtractor()
    text = "Server A used Python 3.10 until December 5, 2026."
    start = extractor.extract_valid_from(text, REFERENCE)
    end = extractor.extract_valid_until(text, REFERENCE)

    assert start is None
    assert end is not None
    assert start is None or datetime.fromisoformat(end) >= datetime.fromisoformat(start)


def test_rule_fallback_routes_reversed_explicit_interval_to_review():
    class OneSentenceNlp:
        @staticmethod
        def process(text):
            return [SimpleNamespace(text=text)]

    source = SourceRecord(source_id="S-REVERSED", source_type="direct_user", received_at=REFERENCE)
    text = "Server A used Python 3.10 from December 5, 2026 until December 1, 2026."
    result = RuleBasedFactExtractor(nlp=OneSentenceNlp()).extract(text, source)

    assert result.facts == []
    assert len(result.review_items) == 1
    fact = result.review_items[0].fact_snapshot
    assert fact is not None
    assert datetime.fromisoformat(fact.valid_until) < datetime.fromisoformat(fact.valid_from)


def test_uncertain_historical_end_only_fact_keeps_null_start_and_end_date():
    class OneSentenceNlp:
        @staticmethod
        def process(text):
            return [SimpleNamespace(text=text)]

    source = SourceRecord(source_id="S-UNCERTAIN-END", source_type="direct_user", received_at=REFERENCE)
    text = "Server A might have used Python 3.10 until December 5, 2026."
    result = RuleBasedFactExtractor(nlp=OneSentenceNlp()).extract(text, source)

    assert result.facts == []
    snapshot = result.review_items[0].fact_snapshot
    assert snapshot is not None
    assert snapshot.certainty.value == "UNCERTAIN"
    assert snapshot.valid_from is None
    assert snapshot.valid_until == "2026-12-05T00:00:00+00:00"


def test_removed_legacy_fields_are_absent_from_extraction_models():
    from memorymesh.schemas.memory import ExtractedFactWithEmbedding

    obsolete = {"claim_type", "polarity", "hedged", "reported_by", "extraction_confidence"}
    assert not obsolete.intersection(ExtractedFact.model_fields)
    assert "embedding_model" not in ExtractedFactWithEmbedding.model_fields
    fact = ExtractedFact(text="Server A uses Python 3.12", subject="Server A", attribute="python_version", value="3.12", source_id="S1")
    with pytest.raises(ValueError):
        ExtractedFactWithEmbedding(fact=fact, embedding=[0.1], embedding_model="old-metadata")


def test_source_record_tracks_event_and_receipt_times():
    source = SourceRecord(source_id="S1", event_date="2026-12-05", received_at=datetime(2026, 12, 5, tzinfo=timezone.utc))
    assert source.event_date == "2026-12-05"
    assert source.received_at.tzinfo is not None


def test_source_record_generates_reference_timestamp_and_event_date_automatically():
    source = SourceRecord(source_type="direct_user")
    assert source.received_at.tzinfo == timezone.utc
    assert source.event_date == source.received_at.date().isoformat()


def test_explicitly_missing_reference_timestamp_is_not_replaced_with_now():
    with pytest.raises(ValueError):
        SourceRecord(source_type="direct_user", received_at=None)
