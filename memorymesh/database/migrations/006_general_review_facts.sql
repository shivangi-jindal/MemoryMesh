-- The review queue may contain confirmed facts held by temporal or consistency
-- safeguards, uncertain/unknown-start facts, or original text for which no
-- structured fact could be extracted. Reviews remain isolated from memories.
ALTER TABLE memory_reviews
    DROP CONSTRAINT IF EXISTS memory_reviews_fact_check;

ALTER TABLE memory_reviews
    ADD CONSTRAINT memory_reviews_fact_check
    CHECK (
        COALESCE(
            (
                fact ? 'certainty'
                AND fact->>'certainty' IN ('CONFIRMED', 'UNCERTAIN')
            )
            OR (
                fact ? 'text'
                AND fact ? 'source_id'
            ),
            FALSE
        )
    ) NOT VALID;
