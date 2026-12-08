from memorymesh.database.queries import SUPPORTING_SOURCES_PROJECTION


STRUCTURED_QUERY = """
WITH query_filters AS (SELECT %s::jsonb AS context)
SELECT m.memory_id, m.text, m.subject, m.attribute, m.value, m.context,
       m.valid_from, m.valid_until, m.created_at, m.expired_at, m.source_id,
       s.source_type, s.source_ref, s.trust_score, s.event_date, s.received_at,
       m.recorded_at, {SUPPORTING_SOURCES_PROJECTION}
FROM memories AS m
JOIN source_records AS s ON s.source_id = m.source_id
CROSS JOIN query_filters AS q
WHERE (%s::text IS NULL OR m.subject_normalized = lower(btrim(%s::text)))
  AND m.fact_kind = 'property'
  AND (%s::text IS NULL OR m.attribute = %s::text)
  AND m.valid_from <= %s
  AND (%s::boolean OR m.valid_until IS NULL OR m.valid_until > %s)
  AND NOT EXISTS (
      SELECT 1 FROM jsonb_each_text(q.context) AS required(key, value)
      WHERE NOT EXISTS (
          SELECT 1 FROM jsonb_each_text(COALESCE(m.context, '{{}}'::jsonb)) AS stored(key, value)
          WHERE lower(btrim(stored.key)) = lower(btrim(required.key))
            AND lower(btrim(stored.value)) = lower(btrim(required.value))
      )
  )
ORDER BY m.valid_from DESC, m.recorded_at DESC, m.memory_id
""".format(SUPPORTING_SOURCES_PROJECTION=SUPPORTING_SOURCES_PROJECTION)


def semantic_query(limit: int) -> str:
    if limit <= 0:
        raise ValueError("limit must be greater than zero")
    return """
    WITH query_embedding AS (SELECT %s::vector AS embedding),
         query_filters AS (SELECT %s::jsonb AS context)
    SELECT m.memory_id, m.text, m.subject, m.attribute, m.value, m.context,
           m.valid_from, m.valid_until, m.created_at, m.expired_at, m.source_id,
           s.source_type, s.source_ref, s.trust_score, s.event_date, s.received_at,
           m.recorded_at, {SUPPORTING_SOURCES_PROJECTION},
           e.embedding <=> query_embedding.embedding AS cosine_distance
    FROM memories AS m
    JOIN memory_embeddings AS e ON e.memory_id = m.memory_id
    JOIN source_records AS s ON s.source_id = m.source_id
    CROSS JOIN query_embedding
    CROSS JOIN query_filters AS q
    WHERE (%s::text IS NULL OR m.subject_normalized = lower(btrim(%s::text)))
      AND (%s::text IS NULL OR m.attribute = %s::text)
      AND m.fact_kind = 'property'
      AND m.valid_from <= %s
      AND (%s::boolean OR m.valid_until IS NULL OR m.valid_until > %s)
      AND NOT EXISTS (
          SELECT 1 FROM jsonb_each_text(q.context) AS required(key, value)
          WHERE NOT EXISTS (
              SELECT 1 FROM jsonb_each_text(COALESCE(m.context, '{{}}'::jsonb)) AS stored(key, value)
              WHERE lower(btrim(stored.key)) = lower(btrim(required.key))
                AND lower(btrim(stored.value)) = lower(btrim(required.value))
          )
      )
    ORDER BY e.embedding <=> query_embedding.embedding
    LIMIT %s
    """.format(SUPPORTING_SOURCES_PROJECTION=SUPPORTING_SOURCES_PROJECTION)
