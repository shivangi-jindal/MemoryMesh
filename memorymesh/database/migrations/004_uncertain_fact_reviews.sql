CREATE TABLE IF NOT EXISTS memory_reviews (
    review_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES source_records(source_id),
    fact JSONB NOT NULL CHECK (fact ? 'certainty' AND fact->>'certainty' = 'UNCERTAIN'),
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING'
        CHECK (status IN ('PENDING', 'CONFIRMED', 'DISMISSED'))
);

CREATE INDEX IF NOT EXISTS memory_reviews_pending_idx
    ON memory_reviews(review_id) WHERE status = 'PENDING';
