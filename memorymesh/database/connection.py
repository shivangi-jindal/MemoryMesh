import os
import re
from importlib.resources import files


class PostgresConnection:
    """Small psycopg connection factory with pgvector type registration."""

    def __init__(self, dsn: str | None = None):
        self.dsn = dsn or os.environ.get("MEMORYMESH_DATABASE_URL")
        if not self.dsn:
            raise ValueError("Pass a PostgreSQL DSN or set MEMORYMESH_DATABASE_URL")

    def connect(self, register_vector_type: bool = True):
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise RuntimeError("Install database extras with: pip install -e '.[retrieval]'") from exc
        connection = psycopg.connect(self.dsn, row_factory=psycopg.rows.dict_row)
        if register_vector_type:
            register_vector(connection)
        return connection

    def fetch_all(self, query: str, parameters: tuple) -> list[dict]:
        with self.connect() as connection:
            return connection.execute(query, parameters).fetchall()

    def apply_migrations(self, embedding_dimension: int) -> None:
        """Apply the bundled idempotent schema migrations for this embedding model."""
        if not 1 <= embedding_dimension <= 2000:
            raise ValueError("embedding_dimension must be between 1 and 2000 for pgvector vector")
        migration_dir = files("memorymesh.database.migrations")
        migrations = sorted(item for item in migration_dir.iterdir() if item.name.endswith(".sql"))
        if not migrations:
            raise RuntimeError("No MemoryMesh database migrations were found")
        with self.connect(register_vector_type=False) as connection:
            for migration in migrations:
                sql = migration.read_text(encoding="utf-8").replace(
                    "__EMBEDDING_DIM__", str(embedding_dimension)
                )
                connection.execute(sql)

    def initialize(self, embedding_dimension: int) -> dict:
        """Apply idempotent migrations, then verify the MemoryMesh schema."""
        self.apply_migrations(embedding_dimension)
        return self.verify_schema(expected_embedding_dimension=embedding_dimension)

    def verify_schema(self, expected_embedding_dimension: int | None = None) -> dict:
        """Inspect required columns, extension, foreign keys, and vector dimension."""
        with self.connect(register_vector_type=False) as connection:
            extension = connection.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') AS installed"
            ).fetchone()["installed"]
            columns = connection.execute(
                """
                SELECT table_name, column_name, is_nullable, column_default
                FROM information_schema.columns
                WHERE table_schema = current_schema()
                  AND table_name IN (
                      'source_records', 'memories', 'memory_embeddings',
                      'memory_replacements', 'memory_reviews', 'memory_sources',
                      'entities', 'memory_relationships'
                  )
                """
            ).fetchall()
            foreign_keys = connection.execute(
                """
                SELECT tc.table_name, kcu.column_name, ccu.table_name AS referenced_table,
                       ccu.column_name AS referenced_column
                FROM information_schema.table_constraints AS tc
                JOIN information_schema.key_column_usage AS kcu
                  ON tc.constraint_name = kcu.constraint_name
                 AND tc.table_schema = kcu.table_schema
                JOIN information_schema.constraint_column_usage AS ccu
                  ON tc.constraint_name = ccu.constraint_name
                 AND tc.table_schema = ccu.table_schema
                WHERE tc.constraint_type = 'FOREIGN KEY'
                  AND tc.table_schema = current_schema()
                """
            ).fetchall()
            constraints = connection.execute(
                """
                SELECT c.relname AS table_name, con.conname AS constraint_name,
                       pg_catalog.pg_get_constraintdef(con.oid) AS definition
                FROM pg_constraint AS con
                JOIN pg_class AS c ON c.oid = con.conrelid
                JOIN pg_namespace AS n ON n.oid = c.relnamespace
                WHERE n.nspname = current_schema()
                  AND c.relname IN ('memories', 'entities', 'memory_relationships')
                """
            ).fetchall()
            indexes = connection.execute(
                """
                SELECT tablename, indexname, indexdef
                FROM pg_indexes
                WHERE schemaname = current_schema()
                  AND tablename IN ('memories', 'memory_relationships')
                """
            ).fetchall()
            embedding_type = connection.execute(
                """
                SELECT pg_catalog.format_type(a.atttypid, a.atttypmod) AS column_type
                FROM pg_attribute AS a
                JOIN pg_class AS c ON c.oid = a.attrelid
                JOIN pg_namespace AS n ON n.oid = c.relnamespace
                WHERE n.nspname = current_schema()
                  AND c.relname = 'memory_embeddings'
                  AND a.attname = 'embedding'
                  AND a.attnum > 0
                  AND NOT a.attisdropped
                """
            ).fetchone()

        expected = {
            "source_records": {"source_id", "source_type", "source_ref", "trust_score", "event_date", "received_at"},
            "memories": {"memory_id", "text", "subject", "subject_normalized", "attribute", "value", "context", "valid_from", "valid_until", "created_at", "expired_at", "source_id", "recorded_at"},
            "memory_embeddings": {"memory_id", "embedding"},
            "memory_replacements": {"new_memory_id", "superseded_memory_id"},
            "memory_reviews": {"review_id", "source_id", "fact", "reason", "status"},
            "memory_sources": {"memory_id", "source_id"},
            "entities": {"entity_id", "canonical_name", "normalized_name", "created_at"},
            "memory_relationships": {
                "relationship_id", "source_entity_id", "predicate", "target_entity_id", "memory_id"
            },
        }
        actual: dict[str, set[str]] = {table: set() for table in expected}
        for row in columns:
            actual[row["table_name"]].add(row["column_name"])
        missing = {table: sorted(names - actual[table]) for table, names in expected.items() if names - actual[table]}
        if not extension:
            raise RuntimeError("PostgreSQL pgvector extension 'vector' is not installed")
        if missing:
            raise RuntimeError(f"MemoryMesh schema is incomplete; missing columns: {missing}")
        fk_pairs = {
            (row["table_name"], row["column_name"], row["referenced_table"], row["referenced_column"])
            for row in foreign_keys
        }
        required_fks = {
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
        }
        if not required_fks.issubset(fk_pairs):
            raise RuntimeError(f"MemoryMesh foreign-key relationships are incomplete: {required_fks - fk_pairs}")
        constraint_definitions = {
            (row["table_name"], row["constraint_name"]): row["definition"].lower()
            for row in constraints
        }
        required_constraints = {
            ("memories", "memories_fact_kind_check"),
            ("entities", "entities_pkey"),
            ("entities", "entities_canonical_name_nonblank_check"),
            ("entities", "entities_normalized_name_nonblank_check"),
            ("entities", "entities_normalized_name_key"),
            ("memory_relationships", "memory_relationships_pkey"),
            ("memory_relationships", "memory_relationships_predicate_nonblank_check"),
            ("memory_relationships", "memory_relationships_source_entity_fk"),
            ("memory_relationships", "memory_relationships_target_entity_fk"),
            ("memory_relationships", "memory_relationships_memory_fk"),
            ("memory_relationships", "memory_relationships_memory_id_key"),
        }
        missing_constraints = required_constraints - set(constraint_definitions)
        if missing_constraints:
            raise RuntimeError(f"MemoryMesh graph constraints are incomplete: {missing_constraints}")
        kind_check = constraint_definitions[("memories", "memories_fact_kind_check")]
        if "property" not in kind_check or "relationship" not in kind_check:
            raise RuntimeError("memories.fact_kind constraint does not allow exactly the supported kinds")
        required_check_fragments = {
            ("entities", "entities_canonical_name_nonblank_check"): "btrim(canonical_name)",
            ("entities", "entities_normalized_name_nonblank_check"): "btrim(normalized_name)",
            ("memory_relationships", "memory_relationships_predicate_nonblank_check"): "btrim(predicate)",
        }
        for key, fragment in required_check_fragments.items():
            definition = constraint_definitions[key]
            if fragment not in definition or "<> ''" not in definition:
                raise RuntimeError(f"{key[1]} does not reject blank values")
        if "unique (normalized_name)" not in constraint_definitions[("entities", "entities_normalized_name_key")]:
            raise RuntimeError("Entity normalized names must be unique")
        if "unique (memory_id)" not in constraint_definitions[("memory_relationships", "memory_relationships_memory_id_key")]:
            raise RuntimeError("Each relationship memory must have one relationship row")
        fk_definitions = {
            (row["table_name"], row["constraint_name"]): row["definition"].lower()
            for row in constraints
        }
        for name in (
            "memory_relationships_source_entity_fk",
            "memory_relationships_target_entity_fk",
            "memory_relationships_memory_fk",
        ):
            definition = fk_definitions[("memory_relationships", name)]
            if "on delete restrict" not in definition:
                raise RuntimeError(f"{name} must preserve referenced graph history with ON DELETE RESTRICT")
        index_definitions = {row["indexname"]: row["indexdef"].lower() for row in indexes}
        index_names = set(index_definitions)
        required_indexes = {
            "memory_relationships_outgoing_idx",
            "memory_relationships_incoming_idx",
            "memories_relationship_validity_idx",
            "memories_property_subject_validity_idx",
            "memories_property_attribute_validity_idx",
        }
        if not required_indexes.issubset(index_names):
            raise RuntimeError(f"MemoryMesh graph indexes are incomplete: {required_indexes - index_names}")
        required_index_columns = {
            "memory_relationships_outgoing_idx": "(source_entity_id, predicate, memory_id)",
            "memory_relationships_incoming_idx": "(target_entity_id, predicate, memory_id)",
            "memories_relationship_validity_idx": "(valid_from, valid_until, memory_id)",
            "memories_property_subject_validity_idx": "(subject_normalized, valid_from)",
            "memories_property_attribute_validity_idx": "(attribute, valid_from)",
        }
        for name, fragment in required_index_columns.items():
            if fragment not in index_definitions[name]:
                raise RuntimeError(f"{name} does not index the required columns")
        for name in (
            "memories_relationship_validity_idx",
            "memories_property_subject_validity_idx",
            "memories_property_attribute_validity_idx",
        ):
            definition = index_definitions[name]
            required_kind = "relationship" if "relationship" in name else "property"
            if f"where (fact_kind = '{required_kind}'::text)" not in definition:
                raise RuntimeError(f"{name} does not filter on fact_kind = '{required_kind}'")
        column_details = {(row["table_name"], row["column_name"]): row for row in columns}
        for key in (
            ("memories", "fact_kind"),
            ("entities", "canonical_name"),
            ("entities", "normalized_name"),
            ("entities", "created_at"),
            ("memory_relationships", "source_entity_id"),
            ("memory_relationships", "predicate"),
            ("memory_relationships", "target_entity_id"),
            ("memory_relationships", "memory_id"),
        ):
            if column_details[key]["is_nullable"] != "NO":
                raise RuntimeError(f"Required graph column {key[0]}.{key[1]} must be NOT NULL")
        if "property" not in (column_details[("memories", "fact_kind")]["column_default"] or ""):
            raise RuntimeError("memories.fact_kind must default to 'property'")
        if "now()" not in (column_details[("entities", "created_at")]["column_default"] or ""):
            raise RuntimeError("entities.created_at must default to now()")
        if not embedding_type:
            raise RuntimeError("memory_embeddings.embedding column was not found")
        match = re.fullmatch(r"vector\((\d+)\)", embedding_type["column_type"])
        if not match:
            raise RuntimeError(f"Expected a fixed-dimension pgvector column; found {embedding_type['column_type']}")
        dimension = int(match.group(1))
        if expected_embedding_dimension is not None and dimension != expected_embedding_dimension:
            raise RuntimeError(
                f"Database embedding dimension is {dimension}, but the model outputs {expected_embedding_dimension}"
            )
        return {"pgvector_installed": True, "embedding_dimension": dimension, "columns": actual}

    def get_embedding_dimension(self) -> int:
        return self.verify_schema()["embedding_dimension"]
