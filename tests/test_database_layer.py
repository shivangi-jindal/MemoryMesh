from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from memorymesh.database.queries import ACTIVE_ATTRIBUTE_QUERY, ACTIVE_ENTITY_QUERY, active_semantic_query
from memorymesh.database.memory_repository import PostgresMemoryRepository
from memorymesh.database.connection import PostgresConnection
from memorymesh.database.entity_identity import canonical_entity_name, normalize_entity_name
from memorymesh.consistency_validation.validation_pipeline import ConsistencyValidationPipeline
from memorymesh.decision_engine.decision_engine import DecisionEngine
from memorymesh.decision_engine.schemas import DecisionAction, DecisionResult, ProcessingStatus, SourceEvidence
from memorymesh.extraction.embedding_generator import EmbeddingGenerator
from memorymesh.execution.execution_pipeline import ExecutionPipeline
from memorymesh.execution.memory_writer import MemoryWriter
from memorymesh.retrieval.attribute_retriever import AttributeRetriever
from memorymesh.retrieval.candidate_merger import CandidateMerger
from memorymesh.retrieval.candidate_ranker import CandidateRanker
from memorymesh.retrieval.entity_retriever import EntityRetriever
from memorymesh.retrieval.retrieval_pipeline import RetrievalPipeline
from memorymesh.retrieval.schemas import IncomingFact, MemoryRecord, RankedCandidate, RetrievalResult, SearchHit
from memorymesh.relationship_detection.detection_pipeline import DetectionPipeline
from memorymesh.retrieval.semantic_retriever import SemanticRetriever
from memorymesh.schemas.memory import (
    ExtractedFact,
    ExtractedFactWithEmbedding,
    FactCertainty,
    ReviewItem,
)
from memorymesh.schemas.source import SourceRecord
from memorymesh.schemas.relationship import AcceptedRelationship, RelationshipClaim

ROOT = Path(__file__).parents[1]
MIGRATION = ROOT / "memorymesh" / "database" / "migrations" / "001_initial_schema.sql"
REPLACEMENT_MIGRATION = ROOT / "memorymesh" / "database" / "migrations" / "002_memory_replacements.sql"
TIMESTAMP_MIGRATION = ROOT / "memorymesh" / "database" / "migrations" / "003_fact_timestamps_and_field_cleanup.sql"
REVIEW_MIGRATION = ROOT / "memorymesh" / "database" / "migrations" / "005_review_start_unknown_facts.sql"
GENERAL_REVIEW_MIGRATION = ROOT / "memorymesh" / "database" / "migrations" / "006_general_review_facts.sql"
SOURCE_LINK_MIGRATION = ROOT / "memorymesh" / "database" / "migrations" / "007_memory_sources.sql"
GRAPH_MIGRATION = ROOT / "memorymesh" / "database" / "migrations" / "008_temporal_relationship_graph.sql"


def test_three_table_schema_has_relationships_and_constraints():
    sql = MIGRATION.read_text(encoding="utf-8").lower()
    assert "create table if not exists source_records" in sql
    assert "create table if not exists memories" in sql
    assert "create table if not exists memory_embeddings" in sql
    assert "source_id text not null references source_records(source_id)" in sql
    assert "memory_id text primary key references memories(memory_id) on delete cascade" in sql
    assert "trust_score >= 0 and trust_score <= 1" in sql
    assert "subject_normalized" in sql
    assert "vector(__embedding_dim__)" in sql


def test_cleanup_migration_adds_timestamps_and_drops_obsolete_columns_safely():
    sql = TIMESTAMP_MIGRATION.read_text(encoding="utf-8").lower()
    assert "add column if not exists created_at timestamptz" in sql
    assert "add column if not exists expired_at timestamptz" in sql
    assert "set created_at = s.received_at" in sql
    assert "set expired_at = null" in sql
    assert "where not exists" in sql
    assert "r.superseded_memory_id = m.memory_id" in sql
    assert "set expired_at = m.valid_until" not in sql
    assert "set valid_until" not in sql
    assert "drop column if exists hedged" in sql
    assert "drop column if exists extraction_confidence" in sql
    assert "drop column if exists model_name" in sql


def test_replacement_migration_has_two_memory_foreign_keys_and_composite_primary_key():
    sql = REPLACEMENT_MIGRATION.read_text(encoding="utf-8").lower()
    assert "create table if not exists memory_replacements" in sql
    assert "new_memory_id text not null references memories(memory_id)" in sql
    assert "superseded_memory_id text not null references memories(memory_id)" in sql
    assert "primary key (new_memory_id, superseded_memory_id)" in sql


def test_temporal_review_migration_allows_confirmed_facts_with_unknown_start():
    sql = REVIEW_MIGRATION.read_text(encoding="utf-8").lower()
    assert "drop constraint if exists memory_reviews_fact_check" in sql
    assert "fact->>'certainty' = 'uncertain'" in sql
    assert "fact->>'valid_from' is null" in sql


def test_uncertain_review_migration_keeps_review_snapshots_outside_active_memories():
    migration = ROOT / "memorymesh" / "database" / "migrations" / "004_uncertain_fact_reviews.sql"
    sql = migration.read_text(encoding="utf-8").lower()
    assert "create table if not exists memory_reviews" in sql
    assert "source_id text not null references source_records(source_id)" in sql
    assert "fact ? 'certainty' and fact->>'certainty' = 'uncertain'" in sql
    assert "status text not null default 'pending'" in sql


def test_general_review_migration_allows_confirmed_and_uncertain_snapshots():
    sql = GENERAL_REVIEW_MIGRATION.read_text(encoding="utf-8").lower()
    assert "drop constraint if exists memory_reviews_fact_check" in sql
    assert "fact ? 'certainty'" in sql
    assert "'confirmed', 'uncertain'" in sql
    assert "fact ? 'text'" in sql
    assert "fact ? 'source_id'" in sql
    assert "coalesce(" in sql
    assert ") not valid" in sql
    assert "delete from memory_reviews" not in sql
    assert "update memory_reviews" not in sql


def test_review_constraint_migrations_do_not_revalidate_existing_rows():
    earlier_review_migration = REVIEW_MIGRATION.read_text(encoding="utf-8").lower()
    general_review_migration = GENERAL_REVIEW_MIGRATION.read_text(encoding="utf-8").lower()

    assert ") not valid" in earlier_review_migration
    assert ") not valid" in general_review_migration


@pytest.mark.skipif(
    not os.environ.get("MEMORYMESH_TEST_DATABASE_URL"),
    reason="set MEMORYMESH_TEST_DATABASE_URL to run isolated PostgreSQL migration verification",
)
def test_review_migrations_preserve_legacy_and_accept_property_and_relationship_records():
    import json
    from uuid import uuid4

    import psycopg

    dsn = os.environ["MEMORYMESH_TEST_DATABASE_URL"]
    schema = f"memorymesh_review_migration_test_{uuid4().hex}"
    migration_005 = REVIEW_MIGRATION.read_text(encoding="utf-8")
    migration_006 = GENERAL_REVIEW_MIGRATION.read_text(encoding="utf-8")
    legacy_snapshot = {
        "memory_id": "M-a50de86a61e3",
        "text": "Legacy pending review snapshot.",
        "subject": "Service A",
        "attribute": "database",
        "value": "PostgreSQL",
        "valid_from": "2026-12-01T00:00:00+00:00",
    }

    with psycopg.connect(dsn, autocommit=True, row_factory=psycopg.rows.dict_row) as connection:
        connection.execute(f'CREATE SCHEMA "{schema}"')
        try:
            connection.execute(f'SET search_path TO "{schema}"')
            connection.execute("CREATE TABLE source_records (source_id TEXT PRIMARY KEY)")
            connection.execute(
                """
                CREATE TABLE memory_reviews (
                    review_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL REFERENCES source_records(source_id),
                    fact JSONB NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING'
                        CHECK (status IN ('PENDING', 'CONFIRMED', 'DISMISSED'))
                )
                """
            )
            connection.execute("INSERT INTO source_records VALUES ('S_LEGACY')")
            connection.execute(
                "INSERT INTO memory_reviews (review_id, source_id, fact, reason) VALUES (%s, %s, %s, %s)",
                ("M-a50de86a61e3", "S_LEGACY", json.dumps(legacy_snapshot), "Legacy review"),
            )

            # The migration runner replays migrations on startup; verify both
            # that first application and a subsequent reapplication are safe.
            for _ in range(2):
                connection.execute(migration_005)
                connection.execute(migration_006)

            preserved = connection.execute(
                "SELECT source_id, fact, reason, status FROM memory_reviews WHERE review_id = %s",
                ("M-a50de86a61e3",),
            ).fetchone()
            assert preserved == {
                "source_id": "S_LEGACY",
                "fact": legacy_snapshot,
                "reason": "Legacy review",
                "status": "PENDING",
            }

            property_fact = {
                "text": "Service A uses PostgreSQL.",
                "subject": "Service A",
                "attribute": "database",
                "value": "PostgreSQL",
                "certainty": "CONFIRMED",
                "source_id": "S_PROPERTY",
            }
            relationship_fact = {
                "kind": "relationship",
                "text": "Service A depends on Database B.",
                "source_entity": "Service A",
                "predicate": "depends on",
                "target_entity": "Database B",
                "certainty": "UNCERTAIN",
                "source_id": "S_RELATIONSHIP",
            }
            connection.execute("INSERT INTO source_records VALUES ('S_PROPERTY'), ('S_RELATIONSHIP')")
            connection.execute(
                "INSERT INTO memory_reviews (review_id, source_id, fact, reason) VALUES (%s, %s, %s, %s), (%s, %s, %s, %s)",
                (
                    "R_PROPERTY", "S_PROPERTY", json.dumps(property_fact), "Property review",
                    "R_RELATIONSHIP", "S_RELATIONSHIP", json.dumps(relationship_fact), "Relationship review",
                ),
            )
            assert connection.execute(
                "SELECT count(*) AS count FROM memory_reviews WHERE review_id IN ('R_PROPERTY', 'R_RELATIONSHIP')"
            ).fetchone()["count"] == 2

            with connection.transaction():
                with pytest.raises(psycopg.errors.CheckViolation):
                    with connection.transaction():
                        connection.execute(
                            "INSERT INTO memory_reviews (review_id, source_id, fact, reason) VALUES (%s, %s, %s, %s)",
                            ("R_INVALID", "S_PROPERTY", json.dumps({"value": "unstructured"}), "Invalid"),
                        )
        finally:
            connection.execute(f'DROP SCHEMA "{schema}" CASCADE')


def test_source_link_migration_backfills_original_memory_attribution():
    sql = SOURCE_LINK_MIGRATION.read_text(encoding="utf-8").lower()
    assert "create table if not exists memory_sources" in sql
    assert "memory_id text not null references memories(memory_id)" in sql
    assert "source_id text not null references source_records(source_id)" in sql
    assert "primary key (memory_id, source_id)" in sql
    assert "select memory_id, source_id from memories" in " ".join(sql.split())
    assert "on conflict (memory_id, source_id) do nothing" in sql


def test_temporal_relationship_migration_is_additive_and_has_required_constraints_and_indexes():
    sql = GRAPH_MIGRATION.read_text(encoding="utf-8").lower()
    normalized = " ".join(sql.split())
    assert "add column if not exists fact_kind text" in normalized
    assert "set fact_kind = 'property' where fact_kind is null" in normalized
    assert "alter column fact_kind set default 'property'" in normalized
    assert "alter column fact_kind set not null" in normalized
    assert "check (fact_kind in ('property', 'relationship'))" in normalized
    assert "create table if not exists entities" in normalized
    assert "entities_normalized_name_key unique (normalized_name)" in normalized
    assert "create table if not exists memory_relationships" in normalized
    assert "on delete restrict" in normalized
    assert "memory_relationships_memory_id_key unique (memory_id)" in normalized
    assert "unique (source_entity_id, predicate" not in normalized
    assert "unique (source_entity_id, predicate, target_entity_id" not in normalized
    for index in (
        "memory_relationships_outgoing_idx",
        "memory_relationships_incoming_idx",
        "memories_relationship_validity_idx",
        "memories_property_subject_validity_idx",
        "memories_property_attribute_validity_idx",
    ):
        assert f"create index if not exists {index}" in normalized


def test_entity_identity_uses_unicode_whitespace_and_case_normalization():
    composed = "  Café   API  "
    decomposed = "cafe\u0301 api"

    assert canonical_entity_name(composed) == "Café API"
    assert normalize_entity_name(composed) == normalize_entity_name(decomposed)
    assert normalize_entity_name("Server A") != normalize_entity_name("Server B")
    with pytest.raises(ValueError, match="must not be blank"):
        normalize_entity_name(" \t ")


def _schema_verification_fixture():
    expected_columns = {
        "source_records": {"source_id", "source_type", "source_ref", "trust_score", "event_date", "received_at"},
        "memories": {"memory_id", "text", "subject", "subject_normalized", "attribute", "value", "context", "valid_from", "valid_until", "created_at", "expired_at", "source_id", "recorded_at", "fact_kind"},
        "memory_embeddings": {"memory_id", "embedding"},
        "memory_replacements": {"new_memory_id", "superseded_memory_id"},
        "memory_reviews": {"review_id", "source_id", "fact", "reason", "status"},
        "memory_sources": {"memory_id", "source_id"},
        "entities": {"entity_id", "canonical_name", "normalized_name", "created_at"},
        "memory_relationships": {"relationship_id", "source_entity_id", "predicate", "target_entity_id", "memory_id"},
    }
    columns = [
        {
            "table_name": table,
            "column_name": column,
            "is_nullable": "NO" if (table, column) in {
                ("memories", "fact_kind"), ("entities", "canonical_name"),
                ("entities", "normalized_name"), ("entities", "created_at"),
                ("memory_relationships", "source_entity_id"),
                ("memory_relationships", "predicate"),
                ("memory_relationships", "target_entity_id"),
                ("memory_relationships", "memory_id"),
            } else "YES",
            "column_default": "'property'::text" if (table, column) == ("memories", "fact_kind")
                else "now()" if (table, column) == ("entities", "created_at") else None,
        }
        for table, names in expected_columns.items() for column in names
    ]
    fk_specs = [
        ("memories", "source_id", "source_records", "source_id"),
        ("memory_embeddings", "memory_id", "memories", "memory_id"),
        ("memory_replacements", "new_memory_id", "memories", "memory_id"),
        ("memory_replacements", "superseded_memory_id", "memories", "memory_id"),
        ("memory_reviews", "source_id", "source_records", "source_id"),
        ("memory_sources", "memory_id", "memories", "memory_id"),
        ("memory_sources", "source_id", "source_records", "source_id"),
        ("memory_relationships", "source_entity_id", "entities", "entity_id"),
        ("memory_relationships", "target_entity_id", "entities", "entity_id"),
        ("memory_relationships", "memory_id", "memories", "memory_id"),
    ]
    foreign_keys = [
        {"table_name": table, "column_name": column, "referenced_table": target, "referenced_column": target_column}
        for table, column, target, target_column in fk_specs
    ]
    constraint_specs = [
        ("memories", "memories_fact_kind_check", "CHECK (fact_kind = ANY (ARRAY['property'::text, 'relationship'::text]))"),
        ("entities", "entities_pkey", "PRIMARY KEY (entity_id)"),
        ("entities", "entities_canonical_name_nonblank_check", "CHECK (btrim(canonical_name) <> '')"),
        ("entities", "entities_normalized_name_nonblank_check", "CHECK (btrim(normalized_name) <> '')"),
        ("entities", "entities_normalized_name_key", "UNIQUE (normalized_name)"),
        ("memory_relationships", "memory_relationships_pkey", "PRIMARY KEY (relationship_id)"),
        ("memory_relationships", "memory_relationships_predicate_nonblank_check", "CHECK (btrim(predicate) <> '')"),
        ("memory_relationships", "memory_relationships_source_entity_fk", "FOREIGN KEY (source_entity_id) REFERENCES entities(entity_id) ON DELETE RESTRICT"),
        ("memory_relationships", "memory_relationships_target_entity_fk", "FOREIGN KEY (target_entity_id) REFERENCES entities(entity_id) ON DELETE RESTRICT"),
        ("memory_relationships", "memory_relationships_memory_fk", "FOREIGN KEY (memory_id) REFERENCES memories(memory_id) ON DELETE RESTRICT"),
        ("memory_relationships", "memory_relationships_memory_id_key", "UNIQUE (memory_id)"),
    ]
    constraints = [
        {"table_name": table, "constraint_name": name, "definition": definition}
        for table, name, definition in constraint_specs
    ]
    index_specs = [
        ("memory_relationships_outgoing_idx", "CREATE INDEX ON memory_relationships (source_entity_id, predicate, memory_id)"),
        ("memory_relationships_incoming_idx", "CREATE INDEX ON memory_relationships (target_entity_id, predicate, memory_id)"),
        ("memories_relationship_validity_idx", "CREATE INDEX ON memories (valid_from, valid_until, memory_id) WHERE (fact_kind = 'relationship'::text)"),
        ("memories_property_subject_validity_idx", "CREATE INDEX ON memories (subject_normalized, valid_from) WHERE (fact_kind = 'property'::text)"),
        ("memories_property_attribute_validity_idx", "CREATE INDEX ON memories (attribute, valid_from) WHERE (fact_kind = 'property'::text)"),
    ]
    indexes = [{"tablename": "memories", "indexname": name, "indexdef": definition} for name, definition in index_specs]
    return columns, foreign_keys, constraints, indexes


class SchemaVerificationConnection:
    def __init__(self, missing_constraint=None, missing_index=None):
        self.columns, self.foreign_keys, self.constraints, self.indexes = _schema_verification_fixture()
        self.constraints = [row for row in self.constraints if row["constraint_name"] != missing_constraint]
        self.indexes = [row for row in self.indexes if row["indexname"] != missing_index]

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, query):
        if "pg_extension" in query:
            return FakeCursor([{"installed": True}])
        if "information_schema.columns" in query:
            return FakeCursor(self.columns)
        if "table_constraints" in query:
            return FakeCursor(self.foreign_keys)
        if "pg_constraint" in query:
            return FakeCursor(self.constraints)
        if "pg_indexes" in query:
            return FakeCursor(self.indexes)
        if "format_type" in query:
            return FakeCursor([{"column_type": "vector(384)"}])
        raise AssertionError(query)


def test_verify_schema_checks_graph_columns_constraints_indexes_and_foreign_keys(monkeypatch):
    database = PostgresConnection("postgresql://unused")
    connection = SchemaVerificationConnection()
    monkeypatch.setattr(database, "connect", lambda register_vector_type=True: connection)

    result = database.verify_schema(expected_embedding_dimension=384)

    assert result["columns"]["memories"] >= {"fact_kind"}
    assert result["columns"]["entities"] == {"entity_id", "canonical_name", "normalized_name", "created_at"}


@pytest.mark.parametrize(
    ("missing_constraint", "missing_index", "message"),
    [
        ("memories_fact_kind_check", None, "graph constraints are incomplete"),
        (None, "memory_relationships_outgoing_idx", "graph indexes are incomplete"),
    ],
)
def test_verify_schema_fails_clearly_when_graph_schema_is_incomplete(
    monkeypatch, missing_constraint, missing_index, message
):
    database = PostgresConnection("postgresql://unused")
    connection = SchemaVerificationConnection(missing_constraint, missing_index)
    monkeypatch.setattr(database, "connect", lambda register_vector_type=True: connection)

    with pytest.raises(RuntimeError, match=message):
        database.verify_schema()


def test_embedding_generator_reads_actual_model_dimension_and_normalizes(monkeypatch):
    class FakeModel:
        embedding_size = 384

        def embed(self, _texts, batch_size):
            assert batch_size == 1
            return iter([SimpleNamespace(tolist=lambda: [3.0] + [0.0] * 383)])

    class FakeTextEmbedding:
        def __init__(self, model_name, cache_dir, providers, local_files_only):
            assert model_name == "sentence-transformers/all-MiniLM-L6-v2"
            assert providers == ["CPUExecutionProvider"]
            assert cache_dir is None
            assert local_files_only is False
            self.model = FakeModel()
            self.embedding_size = self.model.embedding_size

        def embed(self, *args, **kwargs):
            return self.model.embed(*args, **kwargs)

    monkeypatch.setitem(
        __import__("sys").modules,
        "fastembed",
        SimpleNamespace(TextEmbedding=FakeTextEmbedding),
    )
    generator = EmbeddingGenerator()
    assert generator.output_dimension == 384
    vector = generator.generate("a supporting sentence")
    assert len(vector) == 384
    assert vector[0] == 1.0


def test_migrations_execute_complete_files_with_dimension_and_one_transaction(monkeypatch):
    class MigrationConnection:
        def __init__(self):
            self.statements = []
            self.enter_count = 0
            self.exit_count = 0
            self.exit_error_type = None

        def __enter__(self):
            self.enter_count += 1
            return self

        def __exit__(self, error_type, *_args):
            self.exit_count += 1
            self.exit_error_type = error_type
            return False

        def execute(self, statement):
            self.statements.append(statement)

    fake = MigrationConnection()
    database = PostgresConnection("postgresql://unused")
    connect_options = []

    def connect(register_vector_type=True):
        connect_options.append(register_vector_type)
        return fake

    monkeypatch.setattr(database, "connect", connect)
    database.apply_migrations(384)

    migration_dir = ROOT / "memorymesh" / "database" / "migrations"
    expected_scripts = [
        path.read_text(encoding="utf-8").replace("__EMBEDDING_DIM__", "384")
        for path in sorted(migration_dir.glob("*.sql"))
    ]
    assert fake.statements == expected_scripts
    assert len(fake.statements) == len(expected_scripts)
    assert any(
        "exists; leave unknown historical lifecycle times NULL." in script
        and "-- when no such link exists; leave unknown historical lifecycle times NULL." in script
        for script in fake.statements
    )
    assert all("__EMBEDDING_DIM__" not in script for script in fake.statements)
    assert any("embedding VECTOR(384)" in script for script in fake.statements)
    assert "CREATE TABLE IF NOT EXISTS schema_migrations" not in "\n".join(fake.statements)
    assert connect_options == [False]
    assert fake.enter_count == 1
    assert fake.exit_count == 1
    assert fake.exit_error_type is None


def _row(
    memory_id: str, subject: str = "Server A", attribute: str = "python_version",
    context=None, value: str = "3.12",
):
    return {
        "memory_id": memory_id,
        "text": f"{subject} runs Python {value}",
        "subject": subject,
        "attribute": attribute,
        "value": value,
        "context": context or {"environment": "production"},
        "valid_from": datetime(2026, 12, 5, 7, tzinfo=timezone.utc),
        "valid_until": None,
        "created_at": datetime(2026, 12, 5, 9, tzinfo=timezone.utc),
        "expired_at": None,
        "recorded_at": datetime(2026, 12, 5, 8, tzinfo=timezone.utc),
        "source_id": f"S-{memory_id}",
        "source_type": "deployment-log",
        "source_ref": f"deployments/{memory_id}",
        "trust_score": 0.85,
        "event_date": date(2026, 12, 5),
        "received_at": datetime(2026, 12, 5, 9, tzinfo=timezone.utc),
    }


class FakeSearchDatabase:
    def __init__(self, entity_rows=None, attribute_rows=None, semantic_rows=None, dimension=3):
        self.entity_rows = entity_rows or []
        self.attribute_rows = attribute_rows or []
        self.semantic_rows = semantic_rows or []
        self.dimension = dimension
        self.calls = []

    def get_embedding_dimension(self):
        return self.dimension

    def fetch_all(self, query, parameters):
        self.calls.append((query, parameters))
        normalized_query = query.lower()
        reference_time = parameters[1] if "cosine_distance" not in normalized_query else parameters[1]

        def valid_at_reference(row):
            start = row.get("valid_from")
            end = row.get("valid_until")
            return start is not None and start <= reference_time and (end is None or end > reference_time)

        if "subject_normalized" in normalized_query:
            return [row for row in self.entity_rows if valid_at_reference(row)]
        if "where m.attribute = %s" in normalized_query:
            return [row for row in self.attribute_rows if valid_at_reference(row)]
        if "cosine_distance" in normalized_query:
            return [dict(row) for row in self.semantic_rows if valid_at_reference(row)]
        raise AssertionError(f"Unexpected query: {query}")


def test_entity_retriever_uses_normalized_subject_and_reference_interval():
    db = FakeSearchDatabase(entity_rows=[_row("M1")])
    reference = datetime(2026, 12, 6, 10, tzinfo=timezone.utc)
    hit = EntityRetriever(db).search(IncomingFact(subject=" server a ", attribute="python_version", valid_from=reference))[0]
    query, parameters = db.calls[0]
    assert "subject_normalized = lower(btrim(%s))" in query
    assert "m.valid_from <= %s" in query
    assert "m.valid_until IS NULL OR m.valid_until > %s" in query
    assert "expired_at IS NULL" not in query
    assert "JOIN source_records AS s ON s.source_id = m.source_id" in query
    assert parameters == (" server a ", reference, reference, 100)
    assert hit.memory.memory_id == "M1"
    assert hit.memory.source_type == "deployment-log"
    assert hit.memory.trust_score == pytest.approx(0.85)
    assert hit.memory.created_at == datetime(2026, 12, 5, 9, tzinfo=timezone.utc)
    assert hit.memory.expired_at is None
    assert hit.memory.recorded_at == datetime(2026, 12, 5, 8, tzinfo=timezone.utc)
    assert "m.recorded_at" in query


def test_attribute_retriever_searches_attribute_memories_at_reference_time():
    db = FakeSearchDatabase(attribute_rows=[_row("M2", subject="Server B")])
    reference = datetime(2026, 12, 6, 10, tzinfo=timezone.utc)
    hits = AttributeRetriever(db).search(IncomingFact(subject="Server A", attribute="python_version", valid_from=reference))
    query, parameters = db.calls[0]
    assert "WHERE m.attribute = %s" in query
    assert "m.valid_from <= %s" in query
    assert "m.valid_until IS NULL OR m.valid_until > %s" in query
    assert "expired_at IS NULL" not in query
    assert "JOIN source_records AS s ON s.source_id = m.source_id" in query
    assert parameters == ("python_version", reference, reference, 100)
    assert hits[0].memory.subject == "Server B"
    assert hits[0].memory.source_ref == "deployments/M2"
    assert hits[0].memory.recorded_at == datetime(2026, 12, 5, 8, tzinfo=timezone.utc)
    assert "m.recorded_at" in query


def test_semantic_retriever_uses_cosine_and_reference_interval():
    row = {**_row("M3"), "cosine_distance": 0.12}
    db = FakeSearchDatabase(semantic_rows=[row])
    reference = datetime(2026, 12, 6, 10, tzinfo=timezone.utc)
    incoming = IncomingFact(subject="Server A", attribute="python_version", valid_from=reference, embedding=[0.1, 0.2, 0.3])
    hits = SemanticRetriever(db).search(incoming, limit=7)
    query, parameters = db.calls[0]
    assert "embedding <=> query_embedding.embedding" in query
    assert "m.valid_from <= %s" in query
    assert "m.valid_until IS NULL OR m.valid_until > %s" in query
    assert "expired_at IS NULL" not in query
    assert "model_name" not in query
    assert "JOIN source_records AS s ON s.source_id = m.source_id" in query
    assert parameters == ([0.1, 0.2, 0.3], reference, reference, 7)
    assert hits[0].cosine_distance == pytest.approx(0.12)
    assert hits[0].memory.event_date == date(2026, 12, 5)
    assert hits[0].memory.received_at == datetime(2026, 12, 5, 9, tzinfo=timezone.utc)
    assert hits[0].memory.recorded_at == datetime(2026, 12, 5, 8, tzinfo=timezone.utc)
    assert "m.recorded_at" in query


def test_incoming_fact_rejects_removed_embedding_model_metadata():
    with pytest.raises(ValueError):
        IncomingFact(subject="Server A", attribute="python_version", embedding_model="old-metadata")


def test_semantic_retriever_rejects_wrong_embedding_dimension():
    db = FakeSearchDatabase(dimension=4)
    incoming = IncomingFact(subject="Server A", attribute="python_version", valid_from="2026-12-06T10:00:00+00:00", embedding=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="database expects 4"):
        SemanticRetriever(db).search(incoming)
    assert db.calls == []


def test_candidate_merger_deduplicates_and_preserves_matched_by():
    memory = MemoryRecord.model_validate(_row("M4"))
    hits_entity = [SearchHit(memory=memory)]
    hits_attribute = [SearchHit(memory=memory)]
    hits_semantic = [SearchHit(memory=memory, cosine_distance=0.2)]
    merged = CandidateMerger().merge(hits_entity, hits_attribute, hits_semantic)
    assert len(merged) == 1
    assert merged[0]["matched_by"] == ["attribute", "entity", "semantic"]
    assert merged[0]["cosine_distance"] == pytest.approx(0.2)
    assert merged[0]["memory"].source_id == "S-M4"
    assert merged[0]["memory"].recorded_at == datetime(2026, 12, 5, 8, tzinfo=timezone.utc)


def test_retrieved_recorded_at_is_available_for_score_calculator_fallback():
    from memorymesh.decision_support.score_calculator import ScoreCalculator, ScoreStatus

    memory = MemoryRecord.model_validate({**_row("M5"), "valid_from": None})
    result = ScoreCalculator().calculate_old(memory, as_of=datetime(2026, 12, 5, 8, tzinfo=timezone.utc))
    assert result.status == ScoreStatus.AVAILABLE
    assert result.timestamp_field == "recorded_at"
    assert result.timestamp_used == memory.recorded_at


def test_identical_facts_with_different_memory_ids_keep_separate_sources():
    first = MemoryRecord.model_validate({**_row("M10"), "source_id": "S10"})
    second = MemoryRecord.model_validate({**_row("M11"), "source_id": "S11"})
    merged = CandidateMerger().merge(
        [SearchHit(memory=first), SearchHit(memory=second)], [], []
    )
    assert len(merged) == 2
    assert {item["memory"].memory_id for item in merged} == {"M10", "M11"}
    assert {item["memory"].source_id for item in merged} == {"S10", "S11"}


def test_retrieval_pipeline_ranks_all_unique_candidates_despite_top_k():
    db = FakeSearchDatabase(
        entity_rows=[_row("M1")],
        attribute_rows=[_row("M1"), _row("M2", subject="Server B")],
        semantic_rows=[{**_row("M2", subject="Server B"), "cosine_distance": 0.03}],
    )
    incoming = IncomingFact(subject="Server A", attribute="python_version", valid_from="2026-12-06T10:00:00+00:00", context={"environment": "production"}, embedding=[0.1, 0.2, 0.3])
    result = RetrievalPipeline(db).retrieve(incoming, top_k=1)
    assert len(result.candidates) == 2
    assert result.top_k == 1
    assert result.total_unique_candidates == 2
    assert result.candidates[0].memory.memory_id == "M1"
    assert result.candidates[0].matched_by == ["attribute", "entity"]


def test_relevant_contradiction_ranked_15th_still_reaches_step_3():
    memories = [_row(f"M{i:02d}", subject=f"Server {i}") for i in range(20)]
    memories[14]["value"] = "3.10"
    semantic_rows = [{**row, "cosine_distance": 0.05} for row in memories[:14]]
    db = FakeSearchDatabase(attribute_rows=memories, semantic_rows=semantic_rows)
    incoming = IncomingFact(
        subject="Server A", attribute="python_version", context={"environment": "production"},
        valid_from="2026-12-06T10:00:00+00:00",
        embedding=[0.1, 0.2, 0.3],
    )

    result = RetrievalPipeline(db).retrieve(incoming, top_k=10)

    assert len(result.candidates) == 20
    assert result.candidates[14].memory.memory_id == "M14"
    assert result.candidates[14].memory.value == "3.10"


def test_all_retrieval_queries_use_validity_interval_not_expired_at():
    for query in (ACTIVE_ENTITY_QUERY, ACTIVE_ATTRIBUTE_QUERY, active_semantic_query(5)):
        normalized = " ".join(query.lower().split())
        assert "m.fact_kind = 'property'" in normalized
        assert "m.valid_from <= %s" in normalized
        assert "m.valid_until is null or m.valid_until > %s" in normalized
        assert "expired_at is null" not in normalized
        assert "from memory_sources as ms" in normalized
        assert "as supporting_sources" in normalized


def test_pipeline_passes_one_reference_time_to_all_search_paths():
    db = FakeSearchDatabase(
        entity_rows=[_row("M1")],
        attribute_rows=[_row("M2", subject="Server B")],
        semantic_rows=[{**_row("M3"), "cosine_distance": 0.2}],
    )
    reference = datetime(2026, 12, 6, 10, tzinfo=timezone.utc)
    incoming = IncomingFact(
        subject="Server A", attribute="python_version", valid_from=reference,
        embedding=[0.1, 0.2, 0.3],
    )

    result = RetrievalPipeline(db).retrieve(incoming)

    assert len(db.calls) == 3
    assert all(call[1][1:3] == (reference, reference) for call in db.calls)
    assert {candidate.memory.memory_id for candidate in result.candidates} == {"M1", "M2", "M3"}


def test_temporal_retrieval_excludes_out_of_interval_and_null_start_rows():
    reference = datetime(2026, 12, 6, 10, tzinfo=timezone.utc)
    rows = [
        _row("M_VALID"),
        {**_row("M_FUTURE"), "valid_from": datetime(2026, 12, 7, tzinfo=timezone.utc)},
        {**_row("M_ENDED"), "valid_until": datetime(2026, 12, 6, 9, tzinfo=timezone.utc)},
        {**_row("M_NULL_START"), "valid_from": None},
    ]
    db = FakeSearchDatabase(entity_rows=rows)

    hits = EntityRetriever(db).search(
        IncomingFact(subject="Server A", attribute="python_version", valid_from=reference)
    )

    assert [hit.memory.memory_id for hit in hits] == ["M_VALID"]


def test_null_start_historical_record_is_excluded_before_and_after_known_end():
    historical = {
        **_row("M_UNKNOWN_START"),
        "valid_from": None,
        "valid_until": datetime(2026, 12, 5, tzinfo=timezone.utc),
    }
    before_end = datetime(2026, 12, 4, tzinfo=timezone.utc)
    after_end = datetime(2026, 12, 6, tzinfo=timezone.utc)

    for reference in (before_end, after_end):
        db = FakeSearchDatabase(entity_rows=[historical])
        hits = EntityRetriever(db).search(
            IncomingFact(subject="Server A", attribute="python_version", valid_from=reference)
        )
        assert hits == []


def test_database_repository_accepts_null_start_with_explicit_historical_end():
    db = FakeStoreDatabase()
    accepted = _accepted("M_END_ONLY")
    accepted.fact.valid_from = None
    accepted.fact.valid_until = "2026-12-01T00:00:00+00:00"

    stored_id = PostgresMemoryRepository(db).store_accepted(_source(), accepted)

    assert stored_id == "M_END_ONLY"
    assert db.memories[stored_id]["valid_from"] is None
    assert db.memories[stored_id]["valid_until"] == datetime(2026, 12, 1, tzinfo=timezone.utc)


def test_memory_superseded_later_is_retrieved_when_valid_at_reference_time():
    reference = datetime(2026, 12, 6, 10, tzinfo=timezone.utc)
    historically_valid = {
        **_row("M_SUPERSEDED"),
        "valid_from": datetime(2026, 12, 1, tzinfo=timezone.utc),
        "valid_until": datetime(2026, 12, 7, tzinfo=timezone.utc),
        "expired_at": datetime(2026, 12, 8, tzinfo=timezone.utc),
    }
    db = FakeSearchDatabase(entity_rows=[historically_valid])

    hits = EntityRetriever(db).search(
        IncomingFact(subject="Server A", attribute="python_version", valid_from=reference)
    )

    assert [hit.memory.memory_id for hit in hits] == ["M_SUPERSEDED"]


def test_future_fact_is_excluded_before_start_and_included_at_and_after_start():
    start = datetime(2030, 1, 15, 9, tzinfo=timezone.utc)
    old = {
        **_row("M_OLD"),
        "valid_from": datetime(2026, 12, 1, tzinfo=timezone.utc),
        "valid_until": start,
        # A scheduled supersession is not effective yet.
        "expired_at": start,
    }
    future = {
        **_row("M_FUTURE"),
        "valid_from": start,
        "valid_until": None,
        "expired_at": None,
        "source_id": "S_FUTURE",
        "source_ref": "deployment/2030",
    }

    for reference, expected_ids in (
        (start - timedelta(microseconds=1), ["M_OLD"]),
        (start, ["M_FUTURE"]),
        (start + timedelta(days=1), ["M_FUTURE"]),
    ):
        database = FakeSearchDatabase(entity_rows=[old, future])
        hits = EntityRetriever(database).search(
            IncomingFact(subject="Server A", attribute="python_version", valid_from=reference)
        )
        assert [hit.memory.memory_id for hit in hits] == expected_ids
        if expected_ids == ["M_FUTURE"]:
            assert hits[0].memory.source_id == "S_FUTURE"
            assert hits[0].memory.source_ref == "deployment/2030"


def test_incoming_null_or_naive_valid_from_fails_without_using_current_time():
    db = FakeSearchDatabase(entity_rows=[_row("M1")])
    with pytest.raises(ValueError, match="valid_from is required"):
        RetrievalPipeline(db).retrieve(IncomingFact(subject="Server A", attribute="python_version"))
    with pytest.raises(ValueError, match="timezone-aware"):
        IncomingFact(subject="Server A", attribute="python_version", valid_from="2026-12-06T10:00:00")


def test_uncertain_extracted_fact_is_rejected_by_confirmed_memory_retrieval_adapter():
    fact = _accepted("M_UNCERTAIN").model_copy(deep=True)
    fact.fact.certainty = FactCertainty.UNCERTAIN

    with pytest.raises(ValueError, match="excluded from confirmed-memory retrieval"):
        IncomingFact.from_extracted(fact)


def test_ranker_orders_by_validity_recency_then_recording_time_and_preserves_similarity():
    older = _row("M_OLDER")
    newer = {**_row("M_NEWER"), "valid_from": datetime(2026, 12, 6, 8, tzinfo=timezone.utc)}
    tie_old = {
        **_row("M_TIE_OLD"),
        "valid_from": datetime(2026, 12, 6, 8, tzinfo=timezone.utc),
        "recorded_at": datetime(2026, 12, 5, 7, tzinfo=timezone.utc),
    }
    tie_new = {
        **_row("M_TIE_NEW"),
        "valid_from": datetime(2026, 12, 6, 8, tzinfo=timezone.utc),
        "recorded_at": datetime(2026, 12, 5, 9, tzinfo=timezone.utc),
    }
    hits = [
        SearchHit(memory=MemoryRecord.model_validate(row), cosine_distance=0.11)
        for row in (older, newer, tie_old, tie_new)
    ]
    merged = CandidateMerger().merge([], [], hits)
    incoming = IncomingFact(
        subject="Server A", attribute="python_version", valid_from="2026-12-06T10:00:00+00:00"
    )

    ranked = CandidateRanker().rank(incoming, merged)

    assert [candidate.memory.memory_id for candidate in ranked] == [
        "M_TIE_NEW", "M_NEWER", "M_TIE_OLD", "M_OLDER"
    ]
    assert all(candidate.semantic_similarity == pytest.approx(0.89) for candidate in ranked)


def test_retrieval_result_remains_compatible_with_downstream_relationship_inputs():
    db = FakeSearchDatabase(entity_rows=[_row("M1")])
    incoming = IncomingFact(
        subject="Server A", attribute="python_version", valid_from="2026-12-06T10:00:00+00:00"
    )

    result = RetrievalPipeline(db).retrieve(incoming)

    candidate = result.candidates[0]
    assert candidate.memory.valid_from == datetime(2026, 12, 5, 7, tzinfo=timezone.utc)
    assert candidate.memory.valid_until is None
    assert candidate.matched_by == ["entity"]
    assert candidate.semantic_similarity == 0.0


class FakeCursor:
    def __init__(self, rows=None, rowcount=0):
        self.rows = rows or []
        self.rowcount = rowcount

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class FakeStoreDatabase:
    def __init__(self, dimension=3):
        self.dimension = dimension
        self.sources = {}
        self.memories = {}
        self.embeddings = {}
        self.replacements = set()
        self.memory_sources = set()
        self.entities = {}
        self.relationships = {}
        self.reviews = {}
        self.fail_embedding = False
        self.fail_replacement = False
        self.fail_memory_source = False
        self.fail_review = False
        self.fail_relationship = False
        self.recorded_at = datetime(2026, 12, 1, 9, tzinfo=timezone.utc)

    def get_embedding_dimension(self):
        return self.dimension

    def connect(self):
        return FakeStoreConnection(self)


class FakeStoreConnection:
    def __init__(self, database):
        self.db = database
        self.before = None

    def __enter__(self):
        self.before = deepcopy((self.db.sources, self.db.memories, self.db.embeddings, self.db.replacements, self.db.memory_sources, self.db.reviews, self.db.entities, self.db.relationships))
        return self

    def __exit__(self, error_type, _error, _traceback):
        if error_type:
            self.db.sources, self.db.memories, self.db.embeddings, self.db.replacements, self.db.memory_sources, self.db.reviews, self.db.entities, self.db.relationships = self.before
        return False

    def execute(self, query, parameters):
        sql = " ".join(query.split()).lower()
        if sql.startswith("select pg_advisory_xact_lock"):
            return FakeCursor()
        if sql.startswith("select m.memory_id, m.text"):
            memory_id = parameters[0]
            memory = self.db.memories.get(memory_id)
            if memory is None:
                return FakeCursor()
            source = self.db.sources[memory["source_id"]]
            embedding = self.db.embeddings.get(memory_id)
            return FakeCursor([{
                **memory,
                "source_type": source["source_type"],
                "source_ref": source["source_ref"],
                "trust_score": source["trust_score"],
                "event_date": source["event_date"],
                "received_at": source["received_at"],
                "stored_embedding": embedding["vector"] if embedding else None,
            }])
        if sql.startswith("select memory_id, valid_from, valid_until, expired_at from memories"):
            subject_normalized, attribute, context = parameters
            expected_context = context.obj
            return FakeCursor([
                {
                    "memory_id": memory_id,
                    "valid_from": memory["valid_from"],
                    "valid_until": memory["valid_until"],
                    "expired_at": memory["expired_at"],
                }
                for memory_id, memory in sorted(
                    self.db.memories.items(),
                    key=lambda item: (item[1]["valid_from"] or datetime.min.replace(tzinfo=timezone.utc), item[0]),
                )
                if memory["subject"].strip().lower() == subject_normalized
                and memory["attribute"] == attribute
                and memory["context"] == expected_context
                and memory.get("fact_kind", "property") == "property"
                and memory["valid_from"] is not None
            ])
        if sql.startswith("select source_type, source_ref, trust_score"):
            source = self.db.sources.get(parameters[0])
            return FakeCursor([source] if source is not None else [])
        if sql.startswith("insert into entities"):
            entity_id, canonical_name, normalized_name = parameters
            if normalized_name not in self.db.entities:
                self.db.entities[normalized_name] = {
                    "entity_id": entity_id,
                    "canonical_name": canonical_name,
                    "normalized_name": normalized_name,
                }
            return FakeCursor(rowcount=1)
        if sql.startswith("select entity_id, canonical_name, normalized_name from entities"):
            entity = self.db.entities.get(parameters[0])
            return FakeCursor([entity] if entity is not None else [])
        if sql.startswith("select relationship_id, source_entity_id, predicate, target_entity_id, memory_id"):
            relation = next(
                (item for item in self.db.relationships.values() if item["memory_id"] == parameters[0]),
                None,
            )
            return FakeCursor([relation] if relation is not None else [])
        if sql.startswith("select memory_id from memories where memory_id = %s for update"):
            memory = self.db.memories.get(parameters[0])
            return FakeCursor([{"memory_id": parameters[0]}] if memory is not None else [])
        if sql.startswith("select review_id, source_id, fact, reason, status from memory_reviews where review_id"):
            review = self.db.reviews.get(parameters[0])
            return FakeCursor([review] if review is not None else [])
        if sql.startswith("select r.review_id, r.source_id, r.fact, r.reason, r.status"):
            return FakeCursor([
                {
                    **review,
                    "source_type": self.db.sources[review["source_id"]]["source_type"],
                    "source_ref": self.db.sources[review["source_id"]]["source_ref"],
                    "trust_score": self.db.sources[review["source_id"]]["trust_score"],
                    "event_date": self.db.sources[review["source_id"]]["event_date"],
                    "received_at": self.db.sources[review["source_id"]]["received_at"],
                }
                for _, review in sorted(self.db.reviews.items())
                if review["status"] == "PENDING"
            ])
        if sql.startswith("insert into memory_reviews"):
            review_id, source_id, fact, reason = parameters
            if self.db.fail_review:
                raise RuntimeError("injected review persistence failure")
            if source_id not in self.db.sources:
                raise AssertionError("review source foreign key missing")
            self.db.reviews.setdefault(review_id, {
                "review_id": review_id,
                "source_id": source_id,
                "fact": fact.obj,
                "reason": reason,
                "status": "PENDING",
            })
            return FakeCursor(rowcount=1)
        if sql.startswith("select superseded_memory_id from memory_replacements"):
            new_memory_id = parameters[0]
            return FakeCursor([
                {"superseded_memory_id": old_id}
                for new_id, old_id in sorted(self.db.replacements)
                if new_id == new_memory_id
            ])
        if sql.startswith("insert into source_records"):
            source_id, source_type, source_ref, trust_score, event_date, received_at = parameters
            self.db.sources.setdefault(source_id, {
                "source_id": source_id,
                "source_type": source_type, "source_ref": source_ref, "trust_score": trust_score,
                "event_date": event_date, "received_at": received_at,
            })
            return FakeCursor(rowcount=1)
        if sql.startswith("select memory_id, subject_normalized"):
            ids = set(parameters[0])
            return FakeCursor([
                {"memory_id": memory_id, "subject_normalized": memory["subject"].strip().lower(),
                 "attribute": memory["attribute"], "context": memory["context"],
                 "valid_from": memory["valid_from"], "valid_until": memory["valid_until"],
                 "expired_at": memory["expired_at"]}
                for memory_id, memory in self.db.memories.items()
                if memory_id in ids and memory["expired_at"] is None
                and memory.get("fact_kind", "property") == "property"
            ])
        if sql.startswith("insert into memory_relationships"):
            relationship_id, source_entity_id, predicate, target_entity_id, memory_id = parameters
            if self.db.fail_relationship:
                raise RuntimeError("injected relationship insert failure")
            if memory_id not in self.db.memories:
                raise AssertionError("relationship memory foreign key missing")
            if relationship_id in self.db.relationships:
                raise ValueError("duplicate relationship id")
            self.db.relationships[relationship_id] = {
                "relationship_id": relationship_id,
                "source_entity_id": source_entity_id,
                "predicate": predicate,
                "target_entity_id": target_entity_id,
                "memory_id": memory_id,
            }
            return FakeCursor(rowcount=1)
        if sql.startswith("insert into memory_replacements"):
            new_memory_id, superseded_memory_id = parameters
            if self.db.fail_replacement:
                raise RuntimeError("injected replacement-link insert failure")
            if new_memory_id not in self.db.memories or superseded_memory_id not in self.db.memories:
                raise AssertionError("replacement-link memory foreign key missing")
            pair = (new_memory_id, superseded_memory_id)
            if pair in self.db.replacements:
                raise ValueError("duplicate replacement link")
            self.db.replacements.add(pair)
            return FakeCursor(rowcount=1)
        if sql.startswith("update memories set valid_until"):
            valid_until, expired_at, memory_id = parameters
            if memory_id in self.db.memories and self.db.memories[memory_id]["expired_at"] is None:
                self.db.memories[memory_id]["valid_until"] = valid_until
                self.db.memories[memory_id]["expired_at"] = expired_at
                return FakeCursor(rowcount=1)
            return FakeCursor(rowcount=0)
        if sql.startswith("insert into memories"):
            (memory_id, text, subject, attribute, value, context, valid_from,
             valid_until, created_at, source_id, fact_kind) = parameters
            if source_id not in self.db.sources:
                raise AssertionError("memory source foreign key missing")
            if memory_id in self.db.memories:
                raise ValueError("duplicate memory id")
            self.db.memories[memory_id] = {
                "text": text, "subject": subject, "attribute": attribute, "value": value,
                "context": context.obj, "valid_from": valid_from, "valid_until": valid_until,
                "created_at": created_at, "expired_at": None, "source_id": source_id,
                "recorded_at": self.db.recorded_at, "fact_kind": fact_kind,
            }
            return FakeCursor(rowcount=1)
        if sql.startswith("insert into memory_embeddings"):
            memory_id, vector = parameters
            if self.db.fail_embedding:
                raise RuntimeError("injected embedding insert failure")
            if memory_id not in self.db.memories:
                raise AssertionError("embedding memory foreign key missing")
            if memory_id in self.db.embeddings:
                raise ValueError("duplicate embedding id")
            if len(vector) != self.db.dimension:
                raise ValueError("vector dimension mismatch")
            self.db.embeddings[memory_id] = {"vector": vector}
            return FakeCursor(rowcount=1)
        if sql.startswith("insert into memory_sources"):
            memory_id, source_id = parameters
            if memory_id not in self.db.memories or source_id not in self.db.sources:
                raise AssertionError("memory source foreign key missing")
            if self.db.fail_memory_source:
                raise RuntimeError("injected memory source insert failure")
            self.db.memory_sources.add((memory_id, source_id))
            return FakeCursor(rowcount=1)
        raise AssertionError(f"Unexpected SQL: {query}")


def _accepted(
    memory_id="M1", source_id="S1", subject="Server A", value="3.12",
    valid_from=None, valid_until=None,
):
    fact = ExtractedFact(
        memory_id=memory_id, text=f"{subject} runs Python {value}", subject=subject,
        attribute="python_version", value=value, context={"environment": "production"},
        valid_from=valid_from, valid_until=valid_until, source_id=source_id,
    )
    return ExtractedFactWithEmbedding(fact=fact, embedding=[0.1, 0.2, 0.3])


def _relationship_claim(
    *,
    text="Service A depends on Database X.",
    source_entity="Service A",
    predicate="depends on",
    target_entity="Database X",
    context=None,
    valid_from="2026-12-01T00:00:00+00:00",
    valid_until=None,
    certainty=FactCertainty.CONFIRMED,
):
    return RelationshipClaim(
        text=text,
        source_entity=source_entity,
        predicate=predicate,
        target_entity=target_entity,
        context=context if context is not None else {"environment": "production"},
        valid_from=valid_from,
        valid_until=valid_until,
        certainty=certainty,
    )


def _source(source_id="S1"):
    return SourceRecord(source_id=source_id, source_type="deployment-log", trust_score=0.9, event_date="2026-12-05")


def test_store_accepted_relationship_writes_memory_entities_edge_and_provenance_without_embedding():
    database = FakeStoreDatabase()
    repository = PostgresMemoryRepository(database)
    source = _source("S_REL_ACCEPTED")
    claim = _relationship_claim(
        text="Service A depends on Database X in production.",
        valid_from="2026-12-01T00:00:00+00:00",
        valid_until="2027-01-01T00:00:00+00:00",
    )
    accepted = AcceptedRelationship.from_claim(claim, source.source_id)

    result = repository.store_accepted_relationship(source, accepted)

    memory = database.memories[result]
    edge = database.relationships[accepted.relationship_id]
    assert result == accepted.memory_id
    assert memory["fact_kind"] == "relationship"
    assert memory["text"] == claim.text
    assert (memory["subject"], memory["attribute"], memory["value"]) == (
        "Service A", "depends on", "Database X"
    )
    assert memory["context"] == claim.context
    assert memory["valid_from"] == datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert memory["valid_until"] == datetime(2027, 1, 1, tzinfo=timezone.utc)
    assert memory["created_at"] == source.received_at
    assert memory["expired_at"] is None
    assert edge["source_entity_id"] == database.entities["service a"]["entity_id"]
    assert edge["target_entity_id"] == database.entities["database x"]["entity_id"]
    assert edge["predicate"] == "depends on"
    assert edge["memory_id"] == accepted.memory_id
    assert (accepted.memory_id, source.source_id) in database.memory_sources
    assert database.embeddings == {}
    assert database.sources[source.source_id]["trust_score"] == source.trust_score


def test_relationship_entity_resolution_is_exact_and_multiple_targets_coexist():
    database = FakeStoreDatabase()
    repository = PostgresMemoryRepository(database)
    source = _source("S_REL_TARGETS")
    claims = [
        _relationship_claim(target_entity="Database X", text="Service A depends on Database X."),
        _relationship_claim(target_entity="Database Y", text="Service A depends on Database Y."),
        _relationship_claim(
            source_entity=" service   a ", target_entity="Database X",
            text="service a depends on Database X with normalized spelling.",
            context={"environment": "staging"},
            valid_from="2026-12-02T00:00:00+00:00",
        ),
    ]
    accepted = [AcceptedRelationship.from_claim(claim, source.source_id) for claim in claims]

    for operation in accepted:
        repository.store_accepted_relationship(source, operation)

    assert len(database.relationships) == 3
    assert len(database.memories) == 3
    assert len(database.entities) == 3  # exact normalized source and target nodes are reused
    assert len({row["source_entity_id"] for row in database.relationships.values()}) == 1
    assert len({row["target_entity_id"] for row in database.relationships.values()}) == 2
    assert {row["context"]["environment"] for row in database.memories.values()} == {
        "production", "staging"
    }


def test_relationship_assertions_from_independent_sources_keep_separate_evidence_and_retry_is_idempotent():
    database = FakeStoreDatabase()
    repository = PostgresMemoryRepository(database)
    claim = _relationship_claim()
    first_source = _source("S_REL_EVIDENCE_1")
    second_source = _source("S_REL_EVIDENCE_2")
    first = AcceptedRelationship.from_claim(claim, first_source.source_id)
    second = AcceptedRelationship.from_claim(claim, second_source.source_id)

    repository.store_accepted_relationship(first_source, first)
    repository.store_accepted_relationship(first_source, first)
    repository.store_accepted_relationship(second_source, second)

    assert len(database.relationships) == 2
    assert len(database.memories) == 2
    assert (first.memory_id, first_source.source_id) in database.memory_sources
    assert (second.memory_id, second_source.source_id) in database.memory_sources
    assert first.memory_id != second.memory_id
    assert first.relationship_id != second.relationship_id


def test_relationship_persistence_rolls_back_source_entities_memory_and_edge_on_failure():
    database = FakeStoreDatabase()
    database.fail_relationship = True
    source = _source("S_REL_ROLLBACK")
    accepted = AcceptedRelationship.from_claim(_relationship_claim(), source.source_id)

    with pytest.raises(RuntimeError, match="injected relationship insert failure"):
        PostgresMemoryRepository(database).store_accepted_relationship(source, accepted)

    assert database.sources == {}
    assert database.entities == {}
    assert database.memories == {}
    assert database.memory_sources == set()
    assert database.relationships == {}
    assert database.embeddings == {}


def test_uncertain_relationship_review_is_durable_and_never_creates_active_graph_rows():
    database = FakeStoreDatabase()
    repository = PostgresMemoryRepository(database)
    source = _source("S_REL_REVIEW")
    claim = _relationship_claim(certainty=FactCertainty.UNCERTAIN)
    review_item = ReviewItem(
        text=claim.text,
        reason="The relationship is uncertain.",
        source_id=source.source_id,
        relationship_snapshot=claim,
    )

    review_id = repository.store_for_review(source, review_item)
    pending = repository.list_pending_reviews()

    assert review_id in database.reviews
    assert pending[0].fact.source_entity == "Service A"
    assert pending[0].fact.predicate == "depends on"
    assert pending[0].fact.target_entity == "Database X"
    assert pending[0].fact.valid_from == claim.valid_from
    assert pending[0].reason == "The relationship is uncertain."
    assert pending[0].source_id == source.source_id
    assert pending[0].status.value == "PENDING"
    assert database.memories == {}
    assert database.entities == {}
    assert database.relationships == {}
    assert database.embeddings == {}


def test_uncertain_or_unknown_start_relationship_cannot_be_persisted_as_active():
    database = FakeStoreDatabase()
    source = _source("S_REL_INVALID")
    uncertain = AcceptedRelationship.from_claim(
        _relationship_claim(certainty=FactCertainty.UNCERTAIN), source.source_id
    )
    unknown_start = AcceptedRelationship.from_claim(
        _relationship_claim(valid_from=None), source.source_id
    )

    with pytest.raises(ValueError, match="Uncertain relationships cannot"):
        PostgresMemoryRepository(database).store_accepted_relationship(source, uncertain)
    with pytest.raises(ValueError, match="must remain in review"):
        PostgresMemoryRepository(database).store_accepted_relationship(source, unknown_start)
    assert database.memories == {}
    assert database.entities == {}


def test_attach_source_can_add_evidence_to_relationship_memory_without_changing_original_source():
    database = FakeStoreDatabase()
    repository = PostgresMemoryRepository(database)
    original_source = _source("S_REL_ORIGINAL")
    support_source = _source("S_REL_SUPPORT")
    accepted = AcceptedRelationship.from_claim(_relationship_claim(), original_source.source_id)
    repository.store_accepted_relationship(original_source, accepted)

    repository.attach_source(accepted.memory_id, support_source)

    assert (accepted.memory_id, original_source.source_id) in database.memory_sources
    assert (accepted.memory_id, support_source.source_id) in database.memory_sources
    assert database.memories[accepted.memory_id]["source_id"] == original_source.source_id
    assert database.sources[original_source.source_id]["trust_score"] == original_source.trust_score


def _stored_search_rows(database):
    rows = []
    for memory_id, memory in database.memories.items():
        source = database.sources[memory["source_id"]]
        rows.append({
            **_row(
                memory_id,
                subject=memory["subject"],
                attribute=memory["attribute"],
                context=memory["context"],
                value=memory["value"],
            ),
            **{key: value for key, value in memory.items() if key != "fact_kind"},
            "source_type": source["source_type"],
            "source_ref": source["source_ref"],
            "trust_score": source["trust_score"],
            "event_date": source["event_date"],
            "received_at": source["received_at"],
            "supporting_sources": [
                {
                    "source_id": linked_source_id,
                    "source_type": database.sources[linked_source_id]["source_type"],
                    "source_ref": database.sources[linked_source_id]["source_ref"],
                    "trust_score": database.sources[linked_source_id]["trust_score"],
                    "event_date": database.sources[linked_source_id]["event_date"].isoformat(),
                    "received_at": database.sources[linked_source_id]["received_at"],
                }
                for linked_memory_id, linked_source_id in sorted(database.memory_sources)
                if linked_memory_id == memory_id
            ],
        })
    return rows


def test_t13_superseded_fact_is_historical_only_across_all_retrievers_and_pipeline():
    storage = FakeStoreDatabase()
    repository = PostgresMemoryRepository(storage)
    old_start = datetime(2026, 11, 15, tzinfo=timezone.utc)
    old_end = datetime(2026, 12, 7, tzinfo=timezone.utc)
    current_start = datetime(2026, 12, 8, tzinfo=timezone.utc)
    old_source = SourceRecord(
        source_id="S_OLD_T13",
        source_type="deployment-log",
        source_ref="deployments/old-python",
        trust_score=0.9,
        event_date="2026-11-15",
        received_at=datetime(2026, 11, 15, tzinfo=timezone.utc),
    )
    old_fact = _accepted(
        "M_OLD_T13",
        "S_OLD_T13",
        value="3.11",
        valid_from=old_start.isoformat(),
        valid_until=old_end.isoformat(),
    )
    old_fact.fact.created_at = old_source.received_at
    repository.store_accepted(old_source, old_fact)
    old_recorded_at = storage.memories["M_OLD_T13"]["recorded_at"]

    current_source = SourceRecord(
        source_id="S_CURRENT_T13",
        source_type="direct_user",
        source_ref="conversation/current-python",
        trust_score=0.95,
        event_date="2026-12-08",
        received_at=datetime(2026, 12, 8, 10, tzinfo=timezone.utc),
    )
    current_fact = _accepted(
        "M_CURRENT_T13",
        "S_CURRENT_T13",
        value="3.12",
        valid_from=current_start.isoformat(),
    )
    current_fact.fact.created_at = current_source.received_at
    repository.store_accepted(
        current_source,
        current_fact,
        supersedes=["M_OLD_T13"],
    )

    # The old fact remains stored with original provenance and timestamps. Its
    # real-world validity ended Dec 7; expired_at records the later lifecycle
    # update when the replacement was written.
    old_row = storage.memories["M_OLD_T13"]
    assert old_row["valid_until"] == old_end
    assert old_row["expired_at"] is not None
    assert old_row["recorded_at"] == old_recorded_at
    assert old_row["source_id"] == "S_OLD_T13"
    assert storage.sources["S_OLD_T13"]["source_ref"] == "deployments/old-python"
    assert storage.replacements == {("M_CURRENT_T13", "M_OLD_T13")}
    rows = _stored_search_rows(storage)

    references = (
        (old_start - timedelta(microseconds=1), []),
        (old_start, ["M_OLD_T13"]),
        (old_end - timedelta(microseconds=1), ["M_OLD_T13"]),
        (old_end, []),
        (old_end + timedelta(hours=12), []),  # gap before the current fact
        (current_start - timedelta(microseconds=1), []),
        (current_start, ["M_CURRENT_T13"]),
        (current_start + timedelta(microseconds=1), ["M_CURRENT_T13"]),
    )
    retriever_types = (EntityRetriever, AttributeRetriever, SemanticRetriever)
    for retriever_type in retriever_types:
        for reference_time, expected_ids in references:
            search_database = FakeSearchDatabase(
                entity_rows=rows,
                attribute_rows=rows,
                semantic_rows=[{**row, "cosine_distance": 0.1} for row in rows],
            )
            incoming = IncomingFact(
                subject="Server A",
                attribute="python_version",
                context={"environment": "production"},
                valid_from=reference_time,
                embedding=[0.1, 0.2, 0.3],
            )
            hits = retriever_type(search_database).search(incoming)
            assert [hit.memory.memory_id for hit in hits] == expected_ids
            if expected_ids == ["M_OLD_T13"]:
                assert hits[0].memory.source_id == "S_OLD_T13"
                assert hits[0].memory.source_ref == "deployments/old-python"

    # Current-state reasoning sees only the currently valid memory. The expired
    # historical assertion remains available for historical reference times.
    current_query = _accepted(
        "M_QUERY_T13",
        "S_CURRENT_T13",
        value="3.12",
        valid_from=current_start.isoformat(),
    )
    search_database = FakeSearchDatabase(
        entity_rows=rows,
        attribute_rows=rows,
        semantic_rows=[{**row, "cosine_distance": 0.1} for row in rows],
    )
    current_retrieval = RetrievalPipeline(search_database).retrieve(current_query)
    assert [item.memory.memory_id for item in current_retrieval.candidates] == ["M_CURRENT_T13"]
    detection = DetectionPipeline().compare(current_query, current_retrieval)
    assert [item.existing_memory_id for item in detection.comparisons] == ["M_CURRENT_T13"]
    decision = DecisionEngine().decide(
        current_query,
        current_source,
        current_retrieval,
        detection,
    )
    assert [item.existing_memory_id for item in decision.decisions] == ["M_CURRENT_T13"]
    validation = ConsistencyValidationPipeline().validate(decision, current_retrieval)
    assert validation.status.value == "CLEAR"
    assert storage.reviews == {}


def test_t17_t21_same_fact_adds_source_attribution_without_duplicate_memory():
    storage = FakeStoreDatabase()
    repository = PostgresMemoryRepository(storage)
    original_source = SourceRecord(
        source_id="S_CANONICAL",
        source_type="direct_user",
        source_ref="conversation/original",
        event_date="2026-12-01",
        received_at=datetime(2026, 12, 2, 9, tzinfo=timezone.utc),
    )
    canonical = _accepted(
        "M_CANONICAL",
        original_source.source_id,
        value="3.12",
        valid_from="2026-12-01T00:00:00+00:00",
    )
    canonical.fact.text = "Server A production uses Python 3.12."
    canonical.fact.created_at = original_source.received_at
    repository.store_accepted(original_source, canonical)

    supporting_source = SourceRecord(
        source_id="S_SUPPORT",
        source_type="third_party",
        source_ref="release-notes/verified-python",
        trust_score=0.25,
        event_date="2026-12-06",
        received_at=datetime(2026, 12, 8, 11, tzinfo=timezone.utc),
    )
    incoming = _accepted(
        "M_SUPPORTING_CLAIM",
        supporting_source.source_id,
        value="3.12",
        valid_from="2026-12-01T00:00:00+00:00",
    )
    incoming.fact.text = "Server A production uses Python 3.12."
    incoming.fact.created_at = supporting_source.received_at

    retrieval_database = FakeSearchDatabase(entity_rows=_stored_search_rows(storage))
    retrieved = RetrievalPipeline(retrieval_database).retrieve(incoming)
    detected = DetectionPipeline().compare(incoming, retrieved)
    decision = DecisionEngine().decide(incoming, supporting_source, retrieved, detected)
    validation = ConsistencyValidationPipeline().validate(decision, retrieved)

    assert len(retrieved.candidates) == 1
    assert detected.comparisons[0].relationship.value == "CONSISTENT"
    assert decision.decisions[0].action == DecisionAction.RETAIN
    assert decision.decisions[0].source_to_attach.trust_score == 0.25
    assert validation.status.value == "CLEAR"

    execution = ExecutionPipeline(MemoryWriter(repository))
    result = execution.execute(decision, validation, incoming, supporting_source)
    assert result.status.value == "COMPLETED"
    assert result.plan.operations == []
    assert len(result.plan.source_attachments) == 1
    assert result.outcomes[0].operation.value == "ATTACH_SOURCE"
    assert result.outcomes[0].status.value == "SUCCEEDED"

    # The same operation is safe to retry: link uniqueness prevents duplicate
    # attribution, and no memory or embedding is added.
    retried = execution.execute(decision, validation, incoming, supporting_source)
    assert retried.status.value == "COMPLETED"
    assert len(storage.memories) == 1
    assert len(storage.embeddings) == 1
    assert storage.memory_sources == {
        ("M_CANONICAL", "S_CANONICAL"),
        ("M_CANONICAL", "S_SUPPORT"),
    }
    assert storage.memories["M_CANONICAL"]["source_id"] == "S_CANONICAL"
    assert storage.sources["S_CANONICAL"]["trust_score"] == 0.95
    assert storage.sources["S_SUPPORT"]["trust_score"] == 0.25

    rows = _stored_search_rows(storage)
    historical_query = IncomingFact(
        subject="Server A",
        attribute="python_version",
        context={"environment": "production"},
        valid_from=datetime(2026, 12, 7, tzinfo=timezone.utc),
        embedding=[0.1, 0.2, 0.3],
    )
    historical = RetrievalPipeline(FakeSearchDatabase(
        entity_rows=rows,
        attribute_rows=rows,
        semantic_rows=[{**row, "cosine_distance": 0.1} for row in rows],
    )).retrieve(historical_query).candidates[0].memory
    assert historical.memory_id == "M_CANONICAL"
    assert historical.text == canonical.fact.text
    assert historical.source_id == "S_CANONICAL"
    assert historical.event_date.isoformat() == "2026-12-01"
    assert historical.received_at == original_source.received_at
    assert {source.source_id for source in historical.supporting_sources} == {
        "S_CANONICAL", "S_SUPPORT"
    }
    assert {source.source_id: source.trust_score for source in historical.supporting_sources} == {
        "S_CANONICAL": 0.95,
        "S_SUPPORT": 0.25,
    }

    # A later replacement closes validity but preserves the old fact's primary
    # source and every supporting-source link for historical retrieval.
    replacement_source = SourceRecord(
        source_id="S_REPLACEMENT",
        source_type="direct_user",
        source_ref="conversation/replacement",
        event_date="2026-12-09",
        received_at=datetime(2026, 12, 9, 10, tzinfo=timezone.utc),
    )
    replacement = _accepted(
        "M_REPLACEMENT",
        replacement_source.source_id,
        value="3.13",
        valid_from="2026-12-08T00:00:00+00:00",
    )
    replacement.fact.created_at = replacement_source.received_at
    repository.store_accepted(
        replacement_source,
        replacement,
        supersedes=["M_CANONICAL"],
    )
    assert storage.memories["M_CANONICAL"]["source_id"] == "S_CANONICAL"
    assert ("M_CANONICAL", "S_SUPPORT") in storage.memory_sources
    assert ("M_REPLACEMENT", "S_REPLACEMENT") in storage.memory_sources
    historical_after_replacement = RetrievalPipeline(FakeSearchDatabase(
        entity_rows=_stored_search_rows(storage),
        attribute_rows=_stored_search_rows(storage),
        semantic_rows=[
            {**row, "cosine_distance": 0.1}
            for row in _stored_search_rows(storage)
        ],
    )).retrieve(historical_query).candidates[0].memory
    assert historical_after_replacement.memory_id == "M_CANONICAL"
    assert {source.source_id for source in historical_after_replacement.supporting_sources} == {
        "S_CANONICAL", "S_SUPPORT"
    }


def test_store_accepted_persists_source_memory_and_one_embedding():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    source = _source()
    repository.store_accepted(source, _accepted("M1"))
    repository.store_accepted(source, _accepted("M2"))
    assert set(db.sources) == {"S1"}
    assert set(db.memories) == {"M1", "M2"}
    assert set(db.embeddings) == {"M1", "M2"}
    assert db.memories["M1"]["created_at"] == source.received_at
    assert db.memories["M1"]["expired_at"] is None
    assert db.embeddings["M1"] == {"vector": [0.1, 0.2, 0.3]}


def test_store_accepted_rejects_fact_with_non_null_expired_at_before_writing():
    db = FakeStoreDatabase()
    accepted = _accepted("M_EXPIRED")
    accepted.fact.expired_at = datetime(2026, 12, 7, tzinfo=timezone.utc)

    with pytest.raises(ValueError, match="newly accepted memory must have expired_at=None"):
        PostgresMemoryRepository(db).store_accepted(_source(), accepted)

    assert db.sources == {}
    assert db.memories == {}
    assert db.embeddings == {}


def test_store_accepted_rejects_uncertain_fact_even_if_called_directly():
    db = FakeStoreDatabase()
    accepted = _accepted("M_UNCERTAIN")
    accepted.fact.certainty = FactCertainty.UNCERTAIN

    with pytest.raises(ValueError, match="Uncertain facts cannot be stored as active memories"):
        PostgresMemoryRepository(db).store_accepted(_source(), accepted)

    assert db.sources == {}
    assert db.memories == {}
    assert db.embeddings == {}


def test_uncertain_review_is_persisted_for_later_review_without_active_memory_or_embedding():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    source = _source("S_REVIEW")
    fact = ExtractedFact(
        memory_id="R_UNCERTAIN",
        text="Server A might be running Python 3.13.",
        subject="Server A",
        attribute="python_version",
        value="3.13",
        context={},
        valid_from=None,
        certainty=FactCertainty.UNCERTAIN,
        created_at=source.received_at,
        source_id=source.source_id,
    )
    item = ReviewItem(
        text=fact.text,
        reason="The extracted proposition is uncertain.",
        source_id=source.source_id,
        fact_snapshot=fact,
    )

    review_id = repository.store_for_review(source, item)
    pending = repository.list_pending_reviews()

    assert review_id == fact.memory_id
    assert db.sources[source.source_id]["trust_score"] == source.trust_score
    assert db.memories == {}
    assert db.embeddings == {}
    assert db.reviews[review_id]["status"] == "PENDING"
    assert pending[0].fact == fact
    assert pending[0].fact.valid_from is None
    assert pending[0].fact.certainty == FactCertainty.UNCERTAIN
    assert pending[0].source_id == source.source_id


def test_uncertain_review_exact_retry_is_idempotent_and_conflicting_snapshot_rejected():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    source = _source("S_REVIEW_RETRY")
    fact = ExtractedFact(
        memory_id="R_RETRY", text="Server A may use Python 3.13.",
        subject="Server A", attribute="python_version", value="3.13",
        certainty=FactCertainty.UNCERTAIN, source_id=source.source_id,
    )
    item = ReviewItem(
        text=fact.text, reason="uncertain", source_id=source.source_id, fact_snapshot=fact
    )

    repository.store_for_review(source, item)
    repository.store_for_review(source, item)
    changed = item.model_copy(update={"reason": "changed reason"})
    with pytest.raises(ValueError, match="different review data"):
        repository.store_for_review(source, changed)

    assert len(db.reviews) == 1
    assert db.memories == {}
    assert db.replacements == set()


def test_confirmed_conflict_review_persists_fact_and_source_provenance_without_active_rows():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    source = SourceRecord(
        source_id="S_CONFLICT_REVIEW",
        source_type="third_party",
        source_ref="incident/42",
        event_date="2026-12-05",
        received_at=datetime(2026, 12, 5, 10, tzinfo=timezone.utc),
    )
    fact = _accepted(
        "M_CONFLICT_REVIEW", "S_CONFLICT_REVIEW", valid_from="2026-12-01T00:00:00+00:00"
    ).fact
    item = ReviewItem(
        text=fact.text,
        reason="Overlaps an incompatible stored interval and was held for review.",
        source_id=source.source_id,
        fact_snapshot=fact,
    )

    assert repository.store_for_review(source, item) == fact.memory_id
    assert repository.store_for_review(source, item) == fact.memory_id
    pending = repository.list_pending_reviews()

    assert len(db.reviews) == 1
    assert db.reviews[fact.memory_id]["fact"] == fact.model_dump(mode="json")
    assert db.reviews[fact.memory_id]["reason"] == item.reason
    assert db.memories == {}
    assert db.embeddings == {}
    assert len(pending) == 1
    assert pending[0].fact == fact
    assert pending[0].status.value == "PENDING"
    assert pending[0].source_id == source.source_id
    assert pending[0].source_type == source.source_type
    assert pending[0].source_ref == source.source_ref
    assert pending[0].trust_score == source.trust_score
    assert pending[0].event_date == date(2026, 12, 5)
    assert pending[0].received_at == source.received_at


def test_confirmed_historical_fact_with_unknown_start_is_review_only():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    source = _source("S_UNKNOWN_START")
    fact = _accepted("M_UNKNOWN_START", source.source_id).fact
    fact.valid_from = None
    fact.valid_until = "2026-12-05T00:00:00+00:00"
    item = ReviewItem(
        text=fact.text,
        reason="Historical start is unknown.",
        source_id=source.source_id,
        fact_snapshot=fact,
    )

    repository.store_for_review(source, item)

    assert db.reviews[fact.memory_id]["fact"]["valid_from"] is None
    assert db.reviews[fact.memory_id]["fact"]["valid_until"] == fact.valid_until
    assert db.memories == {}
    assert db.embeddings == {}


def test_unstructured_extraction_review_preserves_text_and_source_idempotently():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    source = _source("S_UNSTRUCTURED")
    item = ReviewItem(
        text="A sentence that does not produce a structured DevOps fact.",
        reason="Could not identify a supported entity and attribute-value pair.",
        source_id=source.source_id,
    )

    first_id = repository.store_for_review(source, item)
    second_id = repository.store_for_review(source, item)
    pending = repository.list_pending_reviews()

    assert first_id == second_id
    assert len(db.reviews) == 1
    assert db.reviews[first_id]["fact"] == {
        "text": item.text,
        "source_id": source.source_id,
    }
    assert pending[0].fact.text == item.text
    assert pending[0].source_id == source.source_id
    assert pending[0].reason == item.reason
    assert pending[0].status.value == "PENDING"
    assert db.memories == {}
    assert db.embeddings == {}


def test_review_required_write_rolls_back_active_transaction_then_persists_review_and_retry_is_idempotent():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(
        _source("S_EXISTING"),
        _accepted(
            "M_EXISTING", "S_EXISTING", value="3.11",
            valid_from="2026-12-01T00:00:00+00:00",
            valid_until="2026-12-10T00:00:00+00:00",
        ),
    )
    old_memory = deepcopy(db.memories["M_EXISTING"])
    source = SourceRecord(
        source_id="S_REVIEWED",
        source_type="direct_user",
        source_ref="conversation/overlap",
        event_date="2026-12-08",
        received_at=datetime(2026, 12, 8, 12, tzinfo=timezone.utc),
    )
    fact = _accepted(
        "M_REVIEWED", "S_REVIEWED", value="3.12",
        valid_from="2026-12-05T00:00:00+00:00",
    )
    fact.fact.created_at = source.received_at
    decision = DecisionResult(
        incoming_memory_id=fact.fact.memory_id,
        incoming_source_id=source.source_id,
        incoming_source=SourceEvidence(
            source_id=source.source_id,
            source_type=source.source_type,
            source_ref=source.source_ref,
            trust_score=source.trust_score,
            event_date=source.event_date,
            received_at=source.received_at,
        ),
        incoming_fact=fact.fact.model_dump(mode="json"),
        status=ProcessingStatus.ACCEPTED,
        action=DecisionAction.ADD,
        reason="test add",
    )
    empty_retrieval = RetrievalResult(candidates=[], top_k=10, total_unique_candidates=0)
    validation = ConsistencyValidationPipeline().validate(decision, empty_retrieval)
    assert validation.status.value == "CLEAR"
    execution = ExecutionPipeline(MemoryWriter(repository))

    first = execution.execute(decision, validation, fact, source)
    second = execution.execute(decision, validation, fact, source)

    assert first.status.value == "NEEDS_REVIEW"
    assert first.outcomes[0].status.value == "REVIEW_REQUIRED"
    assert first.outcomes[0].review_id == fact.fact.memory_id
    assert second.outcomes[0].review_id == fact.fact.memory_id
    assert db.memories == {"M_EXISTING": old_memory}
    assert set(db.embeddings) == {"M_EXISTING"}
    assert db.sources[source.source_id]["source_ref"] == source.source_ref
    assert len(db.reviews) == 1
    assert db.reviews[fact.fact.memory_id]["fact"] == fact.fact.model_dump(mode="json")
    assert "overlaps stored memory M_EXISTING" in db.reviews[fact.fact.memory_id]["reason"]


def test_review_pending_facts_are_not_in_normal_retrieval_or_relationship_candidates():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    source = _source("S_ISOLATED")
    fact = _accepted("M_ISOLATED", source.source_id).fact
    repository.store_for_review(source, ReviewItem(
        text=fact.text,
        reason="Needs human review.",
        source_id=source.source_id,
        fact_snapshot=fact,
    ))
    search_db = FakeSearchDatabase()
    incoming = _accepted(
        "M_QUERY", source.source_id, valid_from="2026-12-06T00:00:00+00:00"
    )
    result = RetrievalPipeline(search_db).retrieve(incoming)
    detection = DetectionPipeline().compare(incoming, result)

    assert result.candidates == []
    assert detection.comparisons == []
    assert all("memory_reviews" not in query.lower() for query, _ in search_db.calls)


@pytest.mark.parametrize("incoming_source_type", ["third_party", "unclassified_import"])
def test_step5_overlap_hold_is_persisted_and_never_becomes_active_memory(incoming_source_type):
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    old_source = SourceRecord(
        source_id="S_OLD_OVERLAP",
        source_type="direct_user",
        trust_score=0.95,
        source_ref="deployment/old",
        event_date="2026-11-15",
        received_at=datetime(2026, 11, 15, tzinfo=timezone.utc),
    )
    old_accepted = _accepted(
        "M_OLD_OVERLAP", old_source.source_id, value="3.11",
        valid_from="2026-11-15T00:00:00+00:00",
        valid_until="2026-12-10T00:00:00+00:00",
    )
    old_accepted.fact.created_at = old_source.received_at
    repository.store_accepted(old_source, old_accepted)
    old = MemoryRecord(
        memory_id=old_accepted.fact.memory_id,
        text=old_accepted.fact.text,
        subject=old_accepted.fact.subject,
        attribute=old_accepted.fact.attribute,
        value=old_accepted.fact.value,
        context=old_accepted.fact.context,
        valid_from=datetime(2026, 11, 15, tzinfo=timezone.utc),
        valid_until=datetime(2026, 12, 10, tzinfo=timezone.utc),
        created_at=old_source.received_at,
        recorded_at=db.memories[old_accepted.fact.memory_id]["recorded_at"],
        source_id=old_source.source_id,
        source_type=old_source.source_type,
        source_ref=old_source.source_ref,
        trust_score=old_source.trust_score,
        event_date=date(2026, 11, 15),
        received_at=old_source.received_at,
    )
    candidate = RankedCandidate(
        memory=old,
        matched_by=["entity", "attribute"],
        semantic_similarity=0.9,
        context_match="match",
        relevance_score=0.9,
    )
    retrieval = RetrievalResult(candidates=[candidate], top_k=10, total_unique_candidates=1)
    source = SourceRecord(
        source_id="S_NEW_OVERLAP",
        source_type=incoming_source_type,
        source_ref="conversation/new",
        event_date="2026-12-08",
        received_at=datetime(2026, 12, 8, 12, tzinfo=timezone.utc),
    )
    accepted = _accepted(
        "M_NEW_OVERLAP", source.source_id, value="3.12",
        valid_from="2026-12-01T00:00:00+00:00",
    )
    accepted.fact.created_at = source.received_at
    before_old = deepcopy(db.memories[old.memory_id])
    detected = DetectionPipeline().compare(accepted, retrieval)
    decision = DecisionEngine().decide(
        accepted, source, retrieval, detected,
        as_of=datetime(2026, 12, 8, 12, tzinfo=timezone.utc),
    )
    validation = ConsistencyValidationPipeline().validate(decision, retrieval)

    assert detected.comparisons[0].relationship.value == "CONTRADICTION"
    assert decision.decisions[0].action == DecisionAction.HOLD
    if incoming_source_type == "unclassified_import":
        assert source.trust_score is None
        assert decision.decisions[0].incoming_score.status.value == "missing_trust"
    assert validation.status.value == "NEEDS_REVIEW"
    result = ExecutionPipeline(MemoryWriter(repository)).execute(
        decision, validation, accepted, source
    )

    assert result.status.value == "NEEDS_REVIEW"
    assert result.review_id == accepted.fact.memory_id
    assert db.memories == {old.memory_id: before_old}
    assert set(db.embeddings) == {old.memory_id}
    assert len(db.reviews) == 1
    assert db.reviews[accepted.fact.memory_id]["fact"] == accepted.fact.model_dump(mode="json")
    assert db.sources[source.source_id]["trust_score"] == source.trust_score


def test_high_trust_conflict_replaces_only_after_effective_time_and_keeps_both_sources():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    old_source = SourceRecord(
        source_id="S_OLD_TRUSTED_PATH",
        source_type="third_party",
        source_ref="inventory/old",
        event_date="2026-11-15",
        received_at=datetime(2026, 11, 15, tzinfo=timezone.utc),
    )
    old_fact = _accepted(
        "M_OLD_TRUSTED_PATH",
        old_source.source_id,
        value="3.11",
        valid_from="2026-11-15T00:00:00+00:00",
    )
    old_fact.fact.created_at = old_source.received_at
    repository.store_accepted(old_source, old_fact)

    incoming_source = SourceRecord(
        source_id="S_NEW_TRUSTED_PATH",
        source_type="direct_user",
        source_ref="conversation/correction",
        event_date="2026-12-08",
        received_at=datetime(2026, 12, 8, 12, tzinfo=timezone.utc),
    )
    incoming = _accepted(
        "M_NEW_TRUSTED_PATH",
        incoming_source.source_id,
        value="3.12",
        valid_from="2026-12-01T00:00:00+00:00",
    )
    incoming.fact.created_at = incoming_source.received_at
    retrieval = RetrievalPipeline(FakeSearchDatabase(
        entity_rows=_stored_search_rows(db),
        attribute_rows=_stored_search_rows(db),
        semantic_rows=[
            {**row, "cosine_distance": 0.1}
            for row in _stored_search_rows(db)
        ],
    )).retrieve(incoming)
    detected = DetectionPipeline().compare(incoming, retrieval)
    decision = DecisionEngine().decide(
        incoming,
        incoming_source,
        retrieval,
        detected,
        as_of=incoming_source.received_at,
    )
    validation = ConsistencyValidationPipeline().validate(decision, retrieval)

    assert detected.comparisons[0].relationship.value == "CONTRADICTION"
    assert decision.decisions[0].incoming_score.score == 0.95
    assert decision.decisions[0].existing_score.source_trust == 0.5
    assert decision.decisions[0].action == DecisionAction.REPLACE
    assert validation.status.value == "CLEAR"
    result = ExecutionPipeline(MemoryWriter(repository)).execute(
        decision, validation, incoming, incoming_source
    )

    assert result.status.value == "COMPLETED"
    assert db.memories["M_OLD_TRUSTED_PATH"]["valid_until"] == datetime(
        2026, 12, 1, tzinfo=timezone.utc
    )
    assert db.memories["M_OLD_TRUSTED_PATH"]["source_id"] == old_source.source_id
    assert db.memories["M_NEW_TRUSTED_PATH"]["source_id"] == incoming_source.source_id
    assert db.sources[old_source.source_id]["trust_score"] == 0.5
    assert db.sources[incoming_source.source_id]["trust_score"] == 0.95
    assert db.replacements == {("M_NEW_TRUSTED_PATH", "M_OLD_TRUSTED_PATH")}
    assert db.reviews == {}


def test_store_accepted_persists_explicit_valid_until():
    db = FakeStoreDatabase()
    source = _source("S_END")
    accepted = _accepted("M_END", "S_END")
    accepted.fact.valid_until = "2027-01-01T00:00:00+00:00"

    PostgresMemoryRepository(db).store_accepted(source, accepted)

    assert db.memories["M_END"]["valid_until"] == datetime(2027, 1, 1, tzinfo=timezone.utc)


def test_exact_add_retry_returns_existing_memory_without_duplicate_rows():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    source = _source()
    accepted = _accepted("M1")

    assert repository.store_accepted(source, accepted) == "M1"
    assert repository.store_accepted(source, accepted) == "M1"
    assert set(db.memories) == {"M1"}
    assert set(db.embeddings) == {"M1"}
    assert db.replacements == set()


@pytest.mark.parametrize(
    "changed_fact",
    [
        _accepted("M1", value="3.14"),
        ExtractedFactWithEmbedding(
            fact=ExtractedFact(
                memory_id="M1", text="different fact", subject="Server A",
                attribute="python_version", value="3.12", context={"environment": "production"}, source_id="S1",
            ),
            embedding=[0.3, 0.2, 0.1],
        ),
    ],
    ids=["changed-fact", "changed-embedding"],
)
def test_existing_memory_id_with_different_fact_or_embedding_is_rejected(changed_fact):
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    source = _source()
    repository.store_accepted(source, _accepted("M1"))
    before = deepcopy((db.sources, db.memories, db.embeddings, db.replacements))

    with pytest.raises(ValueError, match="already exists with different stored data"):
        repository.store_accepted(source, changed_fact)
    assert (db.sources, db.memories, db.embeddings, db.replacements) == before


@pytest.mark.parametrize(
    ("source_type", "expected"),
    [("direct_user", 0.95), ("system_inference", 0.70), ("third_party", 0.50)],
)
def test_source_trust_policy_assigns_configured_defaults(source_type, expected):
    source = SourceRecord(source_type=source_type, event_date="2026-12-05")
    assert source.trust_score == pytest.approx(expected)


def test_explicit_source_trust_score_overrides_default():
    source = SourceRecord(source_type="direct_user", trust_score=0.42, event_date="2026-12-05")
    assert source.trust_score == pytest.approx(0.42)


def test_unknown_source_type_does_not_receive_default_trust():
    source = SourceRecord(source_type="unclassified_import", event_date="2026-12-05")
    assert source.trust_score is None


@pytest.mark.parametrize("invalid", [-0.01, 1.01, "high"])
def test_invalid_explicit_source_trust_score_is_rejected(invalid):
    with pytest.raises(ValueError):
        SourceRecord(source_type="direct_user", trust_score=invalid, event_date="2026-12-05")


def test_source_trust_defaults_can_be_configured_centrally():
    from memorymesh.schemas.source_trust_policy import SourceTrustPolicy

    original = SourceRecord._trust_policy
    try:
        SourceRecord.configure_trust_policy(SourceTrustPolicy({"direct_user": 0.88}))
        source = SourceRecord(source_type="direct_user", event_date="2026-12-05")
        assert source.trust_score == pytest.approx(0.88)
        assert SourceRecord(source_type="third_party", event_date="2026-12-05").trust_score is None
    finally:
        SourceRecord.configure_trust_policy(original)


def test_automatically_assigned_trust_is_persisted_and_source_conflicts_are_rejected():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    trusted_source = SourceRecord(source_id="S_TRUST", source_type="direct_user", event_date="2026-12-05")
    repository.store_accepted(trusted_source, _accepted("M_TRUST", "S_TRUST"))
    assert db.sources["S_TRUST"]["trust_score"] == pytest.approx(0.95)

    # A repeated source ID uses INSERT ... ON CONFLICT DO NOTHING.
    conflicting_record = SourceRecord(
        source_id="S_TRUST", source_type="third_party", trust_score=0.1,
        event_date="2026-12-06",
    )
    with pytest.raises(ValueError, match="already exists with different stored data"):
        repository.store_accepted(conflicting_record, _accepted("M_TRUST_2", "S_TRUST"))
    assert db.sources["S_TRUST"]["trust_score"] == pytest.approx(0.95)
    assert "M_TRUST_2" not in db.memories


def test_store_accepted_requires_matching_vector_dimension():
    db = FakeStoreDatabase(dimension=4)
    with pytest.raises(ValueError, match="expects 4"):
        PostgresMemoryRepository(db).store_accepted(_source(), _accepted())
    assert not db.sources and not db.memories and not db.embeddings


def test_store_accepted_rolls_back_all_rows_if_embedding_insert_fails():
    db = FakeStoreDatabase()
    db.fail_embedding = True
    with pytest.raises(RuntimeError, match="injected"):
        PostgresMemoryRepository(db).store_accepted(_source(), _accepted())
    assert db.sources == {}
    assert db.memories == {}
    assert db.embeddings == {}


def test_store_accepted_rolls_back_memory_and_embedding_if_source_link_fails():
    db = FakeStoreDatabase()
    db.fail_memory_source = True

    with pytest.raises(RuntimeError, match="memory source insert failure"):
        PostgresMemoryRepository(db).store_accepted(_source("S_LINK_FAIL"), _accepted("M_LINK_FAIL", "S_LINK_FAIL"))

    assert db.sources == {}
    assert db.memories == {}
    assert db.embeddings == {}
    assert db.memory_sources == set()


def test_attach_source_failure_rolls_back_new_source_record():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(_source("S_CANONICAL"), _accepted("M_CANONICAL", "S_CANONICAL"))
    db.fail_memory_source = True
    additional = SourceRecord(
        source_id="S_ATTACH_FAIL",
        source_type="third_party",
        event_date="2026-12-06",
        received_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
    )

    with pytest.raises(RuntimeError, match="memory source insert failure"):
        repository.attach_source("M_CANONICAL", additional)

    assert "S_ATTACH_FAIL" not in db.sources
    assert db.memory_sources == {("M_CANONICAL", "S_CANONICAL")}


def test_replacement_closes_old_memory_and_retains_history():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(_source("S1"), _accepted("M1", "S1", value="3.10"))
    original_recorded_at = db.memories["M1"]["recorded_at"]
    repository.store_accepted(
        _source("S2"),
        _accepted("M2", "S2", value="3.12", valid_from="2026-12-02"),
        supersedes=["M1"],
    )
    assert db.memories["M1"]["valid_until"] == datetime(2026, 12, 2, tzinfo=timezone.utc)
    assert db.memories["M1"]["recorded_at"] == original_recorded_at
    assert db.memories["M1"]["created_at"] == db.sources["S1"]["received_at"]
    assert db.memories["M1"]["expired_at"] is not None
    assert db.memories["M1"]["expired_at"].tzinfo == timezone.utc
    assert db.memories["M2"]["valid_until"] is None
    assert db.memories["M2"]["expired_at"] is None
    assert set(db.memories) == {"M1", "M2"}
    assert set(db.embeddings) == {"M1", "M2"}
    assert db.replacements == {("M2", "M1")}


def test_replacement_without_explicit_fact_start_uses_episode_reference_timestamp():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(_source("S1"), _accepted("M1", "S1", value="3.10"))
    new_source = _source("S2")
    repository.store_accepted(
        new_source,
        _accepted("M2", "S2", value="3.12"),
        supersedes=["M1"],
    )
    assert db.memories["M1"]["valid_until"] == new_source.received_at


def test_replacement_closes_at_fact_valid_from_before_optional_effective_at():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(_source("S1"), _accepted("M1", "S1", value="3.10"))
    incoming_valid_from = "2026-12-02T08:30:00+00:00"
    repository.store_accepted(
        _source("S2"),
        _accepted("M2", "S2", value="3.12", valid_from=incoming_valid_from),
        supersedes=["M1"],
        effective_at=datetime(2026, 12, 4, tzinfo=timezone.utc),
    )
    assert db.memories["M1"]["valid_until"] == datetime(2026, 12, 2, 8, 30, tzinfo=timezone.utc)


def test_replacement_uses_earlier_existing_valid_until_and_preserves_original_timestamps():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    old_source = _source("S1")
    repository.store_accepted(old_source, _accepted("M1", "S1", valid_from="2026-01-01T00:00:00+00:00"))
    old_created = db.memories["M1"]["created_at"]
    old_recorded = db.memories["M1"]["recorded_at"]
    db.memories["M1"]["valid_until"] = datetime(2026, 12, 3, tzinfo=timezone.utc)

    repository.store_accepted(
        _source("S2"), _accepted("M2", "S2", valid_from="2026-12-04T00:00:00+00:00"), supersedes=["M1"]
    )

    assert db.memories["M1"]["valid_until"] == datetime(2026, 12, 3, tzinfo=timezone.utc)
    assert db.memories["M1"]["created_at"] == old_created
    assert db.memories["M1"]["recorded_at"] == old_recorded
    assert db.memories["M1"]["expired_at"] is not None


def test_future_replacement_is_scheduled_at_valid_from_and_preserves_provenance():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    old_source = _source("S_OLD")
    repository.store_accepted(
        old_source,
        _accepted("M_OLD", "S_OLD", value="3.10", valid_from="2026-12-01T00:00:00+00:00"),
    )
    original = db.memories["M_OLD"].copy()
    new_source = _source("S_FUTURE")
    effective_at = datetime(2030, 1, 15, 9, tzinfo=timezone.utc)
    replacement = _accepted(
        "M_FUTURE", "S_FUTURE", value="3.12", valid_from=effective_at.isoformat()
    )

    repository.store_accepted(new_source, replacement, supersedes=["M_OLD"])

    old = db.memories["M_OLD"]
    new = db.memories["M_FUTURE"]
    assert old["valid_until"] == effective_at
    assert old["expired_at"] == effective_at
    assert old["created_at"] == original["created_at"]
    assert old["recorded_at"] == original["recorded_at"]
    assert new["valid_from"] == effective_at
    assert new["expired_at"] is None
    assert db.sources["S_FUTURE"]["source_type"] == new_source.source_type
    assert db.embeddings["M_FUTURE"]["vector"] == replacement.embedding
    assert db.replacements == {("M_FUTURE", "M_OLD")}


def test_backdated_fact_is_bounded_by_later_memory_without_replacing_it():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    later_source = _source("S_LATER")
    repository.store_accepted(
        later_source,
        _accepted("M_LATER", "S_LATER", value="3.12", valid_from="2026-12-01T00:00:00+00:00"),
    )
    later_before = db.memories["M_LATER"].copy()
    historical_source = _source("S_BACKDATED")
    historical = _accepted(
        "M_BACKDATED", "S_BACKDATED", value="3.11", valid_from="2026-11-15T00:00:00+00:00"
    )

    repository.store_accepted(historical_source, historical)
    # Repeating the operation remains idempotent despite the derived end bound.
    repository.store_accepted(historical_source, historical)

    inserted = db.memories["M_BACKDATED"]
    assert inserted["valid_from"] == datetime(2026, 11, 15, tzinfo=timezone.utc)
    assert inserted["valid_until"] == datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert inserted["created_at"] == historical_source.received_at
    assert inserted["recorded_at"] == db.recorded_at
    assert db.sources["S_BACKDATED"]["source_id"] == inserted["source_id"]
    assert db.embeddings["M_BACKDATED"]["vector"] == historical.embedding
    assert db.memories["M_LATER"] == later_before
    assert db.replacements == set()

    def as_retrieval_row(memory_id):
        memory = db.memories[memory_id]
        source = db.sources[memory["source_id"]]
        return {
            **_row(memory_id, value=memory["value"]),
            **{key: value for key, value in memory.items() if key != "fact_kind"},
            "source_type": source["source_type"],
            "source_ref": source["source_ref"],
            "trust_score": source["trust_score"],
            "event_date": source["event_date"],
            "received_at": source["received_at"],
        }

    stored_rows = [as_retrieval_row("M_BACKDATED"), as_retrieval_row("M_LATER")]
    start = datetime(2026, 11, 15, tzinfo=timezone.utc)
    boundary = datetime(2026, 12, 1, tzinfo=timezone.utc)
    for reference, expected in (
        (start - timedelta(microseconds=1), []),
        (start, ["M_BACKDATED"]),
        (start + timedelta(days=1), ["M_BACKDATED"]),
        (boundary, ["M_LATER"]),
        (boundary + timedelta(microseconds=1), ["M_LATER"]),
    ):
        search = FakeSearchDatabase(entity_rows=stored_rows)
        hits = EntityRetriever(search).search(
            IncomingFact(subject="Server A", attribute="python_version", valid_from=reference)
        )
        assert [hit.memory.memory_id for hit in hits] == expected


def test_backdated_fact_between_historical_periods_ends_at_next_period_start():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(
        _source("S_OLD"),
        _accepted(
            "M_OLD", "S_OLD", value="3.9",
            valid_from="2026-10-01T00:00:00+00:00",
            valid_until="2026-10-15T00:00:00+00:00",
        ),
    )
    repository.store_accepted(
        _source("S_NEXT"),
        _accepted("M_NEXT", "S_NEXT", value="3.12", valid_from="2026-11-01T00:00:00+00:00"),
    )

    repository.store_accepted(
        _source("S_GAP"),
        _accepted("M_GAP", "S_GAP", value="3.10", valid_from="2026-10-20T00:00:00+00:00"),
    )

    assert db.memories["M_GAP"]["valid_until"] == datetime(2026, 11, 1, tzinfo=timezone.utc)
    assert db.memories["M_OLD"]["valid_until"] == datetime(2026, 10, 15, tzinfo=timezone.utc)
    assert db.memories["M_NEXT"]["valid_until"] is None
    assert db.replacements == set()


@pytest.mark.parametrize(
    ("new_start", "old_end", "reference_expectations"),
    [
        (
            datetime(2026, 12, 1, tzinfo=timezone.utc),
            datetime(2026, 12, 1, tzinfo=timezone.utc),
            [
                (datetime(2026, 12, 1, tzinfo=timezone.utc) - timedelta(microseconds=1), ["M_OLD"]),
                (datetime(2026, 12, 1, tzinfo=timezone.utc), ["M_NEW"]),
                (datetime(2026, 12, 1, tzinfo=timezone.utc) + timedelta(microseconds=1), ["M_NEW"]),
            ],
        ),
        (
            datetime(2026, 12, 3, tzinfo=timezone.utc),
            datetime(2026, 12, 1, tzinfo=timezone.utc),
            [
                (datetime(2026, 12, 2, tzinfo=timezone.utc), []),
                (datetime(2026, 12, 3, tzinfo=timezone.utc), ["M_NEW"]),
                (datetime(2026, 12, 3, tzinfo=timezone.utc) + timedelta(microseconds=1), ["M_NEW"]),
            ],
        ),
    ],
    ids=["touching-boundary", "separated-by-gap"],
)
def test_sequential_incompatible_facts_coexist_and_retrieve_by_effective_time(
    new_start, old_end, reference_expectations
):
    """T16: sequential values remain separate, even when the update arrives late."""
    storage = FakeStoreDatabase()
    repository = PostgresMemoryRepository(storage)
    old_received_at = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
    old_source = SourceRecord(
        source_id="S_OLD",
        source_type="direct_user",
        source_ref="deployment/old",
        trust_score=0.95,
        event_date="2026-11-20",
        received_at=old_received_at,
    )
    old_fact = _accepted(
        "M_OLD",
        "S_OLD",
        value="3.11",
        valid_from="2026-11-15T00:00:00+00:00",
        valid_until=old_end.isoformat(),
    )
    old_fact.fact.created_at = old_received_at
    repository.store_accepted(old_source, old_fact)

    # The report arrives after the new interval has already started. Its
    # effective date, rather than its receipt timestamp, sets the boundary.
    new_received_at = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    new_source = SourceRecord(
        source_id="S_NEW",
        source_type="direct_user",
        source_ref="deployment/new",
        trust_score=0.95,
        event_date="2026-12-08",
        received_at=new_received_at,
    )
    new_fact = _accepted(
        "M_NEW",
        "S_NEW",
        value="3.12",
        valid_from=new_start.isoformat(),
    )
    new_fact.fact.created_at = new_received_at

    def search_row(memory_id):
        memory = storage.memories[memory_id]
        source = storage.sources[memory["source_id"]]
        return {
            **_row(memory_id, value=memory["value"]),
            **{key: value for key, value in memory.items() if key != "fact_kind"},
            "source_type": source["source_type"],
            "source_ref": source["source_ref"],
            "trust_score": source["trust_score"],
            "event_date": source["event_date"],
            "received_at": source["received_at"],
        }

    before_insert_search = FakeSearchDatabase(entity_rows=[search_row("M_OLD")])
    retrieved = RetrievalPipeline(before_insert_search).retrieve(new_fact)
    detected = DetectionPipeline().compare(new_fact, retrieved)
    decision = DecisionEngine().decide(new_fact, new_source, retrieved, detected)
    validation = ConsistencyValidationPipeline().validate(decision, retrieved)
    result = ExecutionPipeline(MemoryWriter(repository)).execute(
        decision, validation, new_fact, new_source
    )

    assert retrieved.candidates == []
    assert detected.comparisons == []
    assert decision.action == DecisionAction.ADD
    assert decision.decisions == []
    assert validation.status.value == "CLEAR"
    assert result.status.value == "COMPLETED"
    assert result.review_id is None
    assert storage.reviews == {}

    assert set(storage.memories) == {"M_OLD", "M_NEW"}
    assert storage.memories["M_OLD"]["valid_until"] == old_end
    assert storage.memories["M_OLD"]["expired_at"] is None
    assert storage.memories["M_NEW"]["valid_from"] == new_start
    assert storage.memories["M_NEW"]["valid_until"] is None
    assert storage.memories["M_NEW"]["created_at"] == new_received_at
    assert storage.memories["M_NEW"]["recorded_at"] == storage.recorded_at
    assert storage.sources["S_OLD"]["source_ref"] == "deployment/old"
    assert storage.sources["S_NEW"]["source_ref"] == "deployment/new"
    assert storage.memories["M_OLD"]["source_id"] == "S_OLD"
    assert storage.memories["M_NEW"]["source_id"] == "S_NEW"
    assert storage.embeddings["M_OLD"]["vector"] == old_fact.embedding
    assert storage.embeddings["M_NEW"]["vector"] == new_fact.embedding
    assert storage.replacements == set()

    stored_rows = [search_row("M_OLD"), search_row("M_NEW")]
    for reference_time, expected_ids in reference_expectations:
        query = IncomingFact(
            subject="Server A",
            attribute="python_version",
            context={"environment": "production"},
            valid_from=reference_time,
            embedding=[0.1, 0.2, 0.3],
        )
        result_at_time = RetrievalPipeline(FakeSearchDatabase(
            entity_rows=stored_rows,
            attribute_rows=stored_rows,
            semantic_rows=[{**row, "cosine_distance": 0.05} for row in stored_rows],
        )).retrieve(query)
        assert [candidate.memory.memory_id for candidate in result_at_time.candidates] == expected_ids


def test_backdated_fact_overlapping_existing_interval_requires_review_and_rolls_back():
    from memorymesh.database.memory_repository import InvalidMemoryIntervalError

    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(
        _source("S_EXISTING"),
        _accepted(
            "M_EXISTING", "S_EXISTING", value="3.12",
            valid_from="2026-12-01T00:00:00+00:00",
            valid_until="2026-12-10T00:00:00+00:00",
        ),
    )
    before = deepcopy((db.sources, db.memories, db.embeddings, db.replacements))

    with pytest.raises(InvalidMemoryIntervalError, match="overlaps stored memory.*review required"):
        repository.store_accepted(
            _source("S_OVERLAP"),
            _accepted("M_OVERLAP", "S_OVERLAP", value="3.11", valid_from="2026-12-05T00:00:00+00:00"),
        )

    assert (db.sources, db.memories, db.embeddings, db.replacements) == before


def test_explicit_backdated_end_crossing_next_start_is_not_rewritten():
    from memorymesh.database.memory_repository import InvalidMemoryIntervalError

    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(
        _source("S_NEXT"),
        _accepted("M_NEXT", "S_NEXT", valid_from="2026-12-01T00:00:00+00:00"),
    )
    before = deepcopy((db.sources, db.memories, db.embeddings, db.replacements))

    with pytest.raises(InvalidMemoryIntervalError, match="overlaps a later stored memory"):
        repository.store_accepted(
            _source("S_BACKDATED"),
            _accepted(
                "M_BACKDATED", "S_BACKDATED",
                valid_from="2026-11-15T00:00:00+00:00",
                valid_until="2026-12-15T00:00:00+00:00",
            ),
        )

    assert (db.sources, db.memories, db.embeddings, db.replacements) == before


def test_backdated_fact_with_same_effective_start_is_rejected_without_duplicate():
    from memorymesh.database.memory_repository import InvalidMemoryIntervalError

    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(
        _source("S_EXISTING"),
        _accepted("M_EXISTING", "S_EXISTING", valid_from="2026-12-01T00:00:00+00:00"),
    )
    before = deepcopy((db.sources, db.memories, db.embeddings, db.replacements))

    with pytest.raises(InvalidMemoryIntervalError, match="already exists with this effective start"):
        repository.store_accepted(
            _source("S_DUPLICATE"),
            _accepted("M_DUPLICATE", "S_DUPLICATE", valid_from="2026-12-01T00:00:00+00:00"),
        )

    assert (db.sources, db.memories, db.embeddings, db.replacements) == before


def test_future_replacement_keeps_old_memory_valid_until_effective_date():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    old_source = _source("S_OLD")
    repository.store_accepted(
        old_source,
        _accepted("M_OLD", "S_OLD", value="3.10", valid_from="2026-12-01T00:00:00+00:00"),
    )
    old_created_at = db.memories["M_OLD"]["created_at"]
    old_recorded_at = db.memories["M_OLD"]["recorded_at"]
    effective_at = datetime(2030, 1, 15, 9, tzinfo=timezone.utc)
    replacement = _accepted(
        "M_FUTURE", "S_FUTURE", value="3.12", valid_from=effective_at.isoformat()
    )
    new_source = _source("S_FUTURE")

    repository.store_accepted(new_source, replacement, supersedes=["M_OLD"])

    old = db.memories["M_OLD"]
    new = db.memories["M_FUTURE"]
    assert old["valid_until"] == effective_at
    assert old["expired_at"] == effective_at
    assert old["created_at"] == old_created_at
    assert old["recorded_at"] == old_recorded_at
    assert new["valid_from"] == effective_at
    assert new["expired_at"] is None
    assert db.sources["S_FUTURE"]["source_id"] == new["source_id"]
    assert db.embeddings["M_FUTURE"]["vector"] == replacement.embedding
    assert db.replacements == {("M_FUTURE", "M_OLD")}


def test_backdated_replacement_interval_is_rolled_back_and_requires_review():
    from memorymesh.database.memory_repository import InvalidMemoryIntervalError

    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(
        _source("S1"), _accepted("M1", "S1", valid_from="2026-12-04T00:00:00+00:00")
    )
    before = deepcopy((db.sources, db.memories, db.embeddings, db.replacements))

    with pytest.raises(InvalidMemoryIntervalError, match="review required"):
        repository.store_accepted(
            _source("S2"), _accepted("M2", "S2", valid_from="2026-12-03T00:00:00+00:00"), supersedes=["M1"]
        )

    assert (db.sources, db.memories, db.embeddings, db.replacements) == before


def test_unrelated_incoming_memory_does_not_close_existing_memory():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(_source("S1"), _accepted("M1", "S1", value="3.10"))
    repository.store_accepted(
        _source("S2"), _accepted("M2", "S2", subject="Server B", value="3.12")
    )
    assert db.memories["M1"]["valid_until"] is None
    assert db.memories["M2"]["valid_until"] is None
    assert db.replacements == set()


def test_one_memory_can_replace_multiple_memories():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(_source("S1"), _accepted("M1", "S1", value="3.10"))
    repository.store_accepted(_source("S2"), _accepted("M2", "S2", value="3.11"))

    repository.store_accepted(
        _source("S3"), _accepted("M3", "S3", value="3.12", valid_from="2026-12-06"),
        supersedes=["M1", "M2"],
    )

    assert db.replacements == {("M3", "M1"), ("M3", "M2")}
    assert db.memories["M1"]["valid_until"] is not None
    assert db.memories["M2"]["valid_until"] is not None
    assert db.memories["M3"]["valid_until"] is None


def test_exact_replacement_retry_returns_existing_memory_and_links():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    source_old = _source("S1")
    source_new = _source("S2")
    repository.store_accepted(source_old, _accepted("M1", "S1", value="3.10"))
    replacement = _accepted("M2", "S2", value="3.12", valid_from="2026-12-06")

    assert repository.store_accepted(source_new, replacement, supersedes=["M1"]) == "M2"
    closed_at = db.memories["M1"]["valid_until"]
    assert repository.store_accepted(source_new, replacement, supersedes=["M1"]) == "M2"

    assert db.memories["M1"]["valid_until"] == closed_at
    assert db.replacements == {("M2", "M1")}
    assert set(db.memories) == {"M1", "M2"}
    assert set(db.embeddings) == {"M1", "M2"}


def test_replacement_retry_with_different_targets_is_rejected():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    source1, source2, source3 = _source("S1"), _source("S2"), _source("S3")
    repository.store_accepted(source1, _accepted("M1", "S1", value="3.10"))
    repository.store_accepted(source2, _accepted("M2", "S2", value="3.11"))
    repository.store_accepted(source3, _accepted("M3", "S3", value="3.12", valid_from="2026-12-06"), supersedes=["M1"])

    before = deepcopy((db.sources, db.memories, db.embeddings, db.replacements))
    with pytest.raises(ValueError, match="different replacement targets"):
        repository.store_accepted(source3, _accepted("M3", "S3", value="3.12", valid_from="2026-12-06"), supersedes=["M2"])
    assert (db.sources, db.memories, db.embeddings, db.replacements) == before


def test_replacement_link_failure_rolls_back_close_memory_and_inserts():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(_source("S1"), _accepted("M1", "S1", value="3.10"))
    db.fail_replacement = True

    with pytest.raises(RuntimeError, match="replacement-link insert failure"):
        repository.store_accepted(
            _source("S2"), _accepted("M2", "S2", value="3.12", valid_from="2026-12-06"),
            supersedes=["M1"],
        )

    assert db.memories["M1"]["valid_until"] is None
    assert "M2" not in db.memories
    assert "M2" not in db.embeddings
    assert db.replacements == set()
    assert "S2" not in db.sources


def test_replacement_links_preserve_complete_chain():
    db = FakeStoreDatabase()
    repository = PostgresMemoryRepository(db)
    repository.store_accepted(_source("S1"), _accepted("M1", "S1", value="3.10"))
    repository.store_accepted(
        _source("S2"), _accepted("M2", "S2", value="3.11", valid_from="2026-12-06"),
        supersedes=["M1"],
    )
    repository.store_accepted(
        _source("S3"), _accepted("M3", "S3", value="3.12", valid_from="2026-12-07"),
        supersedes=["M2"],
    )

    assert db.replacements == {("M2", "M1"), ("M3", "M2")}
    assert all(memory_id in db.memories for link in db.replacements for memory_id in link)
    assert db.memories["M1"]["valid_until"] is not None
    assert db.memories["M2"]["valid_until"] is not None
    assert db.memories["M3"]["valid_until"] is None
