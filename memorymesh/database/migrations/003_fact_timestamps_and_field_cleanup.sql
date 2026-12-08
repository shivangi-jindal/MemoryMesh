ALTER TABLE memories
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS expired_at TIMESTAMPTZ;

-- Intake time is the defensible historical source for created_at.
UPDATE memories AS m
SET created_at = s.received_at
FROM source_records AS s
WHERE s.source_id = m.source_id
  AND m.created_at IS NULL;

-- A non-NULL valid_until does not prove that MemoryMesh superseded a memory.
-- The replacement-link table is the persisted evidence of supersession. Clear
-- any lifecycle timestamp inferred by an earlier version of this migration
-- when no such link exists; leave unknown historical lifecycle times NULL.
UPDATE memories AS m
SET expired_at = NULL
WHERE NOT EXISTS (
    SELECT 1
    FROM memory_replacements AS r
    WHERE r.superseded_memory_id = m.memory_id
);

ALTER TABLE memories ALTER COLUMN created_at SET NOT NULL;

ALTER TABLE memories DROP COLUMN IF EXISTS hedged;
ALTER TABLE memories DROP COLUMN IF EXISTS extraction_confidence;
ALTER TABLE memory_embeddings DROP COLUMN IF EXISTS model_name;

DROP INDEX IF EXISTS memories_active_subject_idx;
DROP INDEX IF EXISTS memories_active_attribute_idx;
CREATE INDEX IF NOT EXISTS memories_active_subject_idx
    ON memories(subject_normalized) WHERE expired_at IS NULL;
CREATE INDEX IF NOT EXISTS memories_active_attribute_idx
    ON memories(attribute) WHERE expired_at IS NULL;
