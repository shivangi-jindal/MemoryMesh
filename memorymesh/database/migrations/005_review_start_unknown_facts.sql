-- Historical facts with no known start cannot enter temporal retrieval safely.
-- Keep their complete snapshots in the existing review queue instead.
ALTER TABLE memory_reviews
    DROP CONSTRAINT IF EXISTS memory_reviews_fact_check;

ALTER TABLE memory_reviews
    ADD CONSTRAINT memory_reviews_fact_check
    CHECK (
        fact->>'certainty' = 'UNCERTAIN'
        OR fact->>'valid_from' IS NULL
    ) NOT VALID;
