-- Keep every source that supports a memory without changing the memory's
-- original source_id or source trust baseline.
CREATE TABLE IF NOT EXISTS memory_sources (
    memory_id TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
    source_id TEXT NOT NULL REFERENCES source_records(source_id),
    PRIMARY KEY (memory_id, source_id)
);

-- Existing memories have one known supporting source through memories.source_id.
INSERT INTO memory_sources (memory_id, source_id)
SELECT memory_id, source_id
FROM memories
ON CONFLICT (memory_id, source_id) DO NOTHING;

CREATE INDEX IF NOT EXISTS memory_sources_source_id_idx
    ON memory_sources(source_id);
