CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS source_records (
    source_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_ref TEXT,
    trust_score DOUBLE PRECISION
        CHECK (trust_score IS NULL OR (trust_score >= 0 AND trust_score <= 1)),
    event_date DATE NOT NULL,
    received_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    memory_id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    subject TEXT NOT NULL,
    subject_normalized TEXT GENERATED ALWAYS AS (lower(btrim(subject))) STORED,
    attribute TEXT NOT NULL,
    value TEXT NOT NULL,
    context JSONB NOT NULL DEFAULT '{}'::jsonb,
    valid_from TIMESTAMPTZ,
    valid_until TIMESTAMPTZ,
    hedged BOOLEAN NOT NULL DEFAULT FALSE,
    source_id TEXT NOT NULL REFERENCES source_records(source_id),
    extraction_confidence DOUBLE PRECISION NOT NULL
        CHECK (extraction_confidence >= 0 AND extraction_confidence <= 1),
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (valid_until IS NULL OR valid_from IS NULL OR valid_until >= valid_from)
);

CREATE TABLE IF NOT EXISTS memory_embeddings (
    memory_id TEXT PRIMARY KEY REFERENCES memories(memory_id) ON DELETE CASCADE,
    embedding VECTOR(__EMBEDDING_DIM__) NOT NULL,
    model_name TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS memories_active_subject_idx
    ON memories(subject_normalized) WHERE valid_until IS NULL;
CREATE INDEX IF NOT EXISTS memories_active_attribute_idx
    ON memories(attribute) WHERE valid_until IS NULL;
CREATE INDEX IF NOT EXISTS memory_embeddings_cosine_idx
    ON memory_embeddings USING hnsw (embedding vector_cosine_ops);
