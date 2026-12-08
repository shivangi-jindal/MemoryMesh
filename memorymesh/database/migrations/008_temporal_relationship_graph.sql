-- Distinguish existing property memories from new relationship evidence.
ALTER TABLE memories
    ADD COLUMN IF NOT EXISTS fact_kind TEXT;

UPDATE memories
SET fact_kind = 'property'
WHERE fact_kind IS NULL;

ALTER TABLE memories
    ALTER COLUMN fact_kind SET DEFAULT 'property',
    ALTER COLUMN fact_kind SET NOT NULL;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'memories_fact_kind_check'
          AND conrelid = 'memories'::regclass
    ) THEN
        ALTER TABLE memories
            ADD CONSTRAINT memories_fact_kind_check
            CHECK (fact_kind IN ('property', 'relationship'));
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    canonical_name TEXT NOT NULL
        CONSTRAINT entities_canonical_name_nonblank_check
        CHECK (btrim(canonical_name) <> ''),
    normalized_name TEXT NOT NULL
        CONSTRAINT entities_normalized_name_nonblank_check
        CHECK (btrim(normalized_name) <> ''),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT entities_normalized_name_key UNIQUE (normalized_name)
);

CREATE TABLE IF NOT EXISTS memory_relationships (
    relationship_id TEXT PRIMARY KEY,
    source_entity_id TEXT NOT NULL,
    predicate TEXT NOT NULL
        CONSTRAINT memory_relationships_predicate_nonblank_check
        CHECK (btrim(predicate) <> ''),
    target_entity_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    CONSTRAINT memory_relationships_source_entity_fk
        FOREIGN KEY (source_entity_id) REFERENCES entities(entity_id) ON DELETE RESTRICT,
    CONSTRAINT memory_relationships_target_entity_fk
        FOREIGN KEY (target_entity_id) REFERENCES entities(entity_id) ON DELETE RESTRICT,
    CONSTRAINT memory_relationships_memory_fk
        FOREIGN KEY (memory_id) REFERENCES memories(memory_id) ON DELETE RESTRICT,
    CONSTRAINT memory_relationships_memory_id_key UNIQUE (memory_id)
);

CREATE INDEX IF NOT EXISTS memory_relationships_outgoing_idx
    ON memory_relationships(source_entity_id, predicate, memory_id);
CREATE INDEX IF NOT EXISTS memory_relationships_incoming_idx
    ON memory_relationships(target_entity_id, predicate, memory_id);
CREATE INDEX IF NOT EXISTS memories_relationship_validity_idx
    ON memories(valid_from, valid_until, memory_id)
    WHERE fact_kind = 'relationship';
CREATE INDEX IF NOT EXISTS memories_property_subject_validity_idx
    ON memories(subject_normalized, valid_from)
    WHERE fact_kind = 'property';
CREATE INDEX IF NOT EXISTS memories_property_attribute_validity_idx
    ON memories(attribute, valid_from)
    WHERE fact_kind = 'property';
