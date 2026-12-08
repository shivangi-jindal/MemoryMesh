CREATE TABLE IF NOT EXISTS memory_replacements (
    new_memory_id TEXT NOT NULL REFERENCES memories(memory_id),
    superseded_memory_id TEXT NOT NULL REFERENCES memories(memory_id),
    PRIMARY KEY (new_memory_id, superseded_memory_id),
    CHECK (new_memory_id <> superseded_memory_id)
);
