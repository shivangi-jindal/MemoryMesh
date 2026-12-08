SUPPORTING_SOURCES_PROJECTION = """
COALESCE((
    SELECT jsonb_agg(
        jsonb_build_object(
            'source_id', supporting_source.source_id,
            'source_type', supporting_source.source_type,
            'source_ref', supporting_source.source_ref,
            'trust_score', supporting_source.trust_score,
            'event_date', supporting_source.event_date,
            'received_at', supporting_source.received_at
        ) ORDER BY supporting_source.source_id
    )
    FROM memory_sources AS ms
    JOIN source_records AS supporting_source ON supporting_source.source_id = ms.source_id
    WHERE ms.memory_id = m.memory_id
), '[]'::jsonb) AS supporting_sources
"""

ACTIVE_ENTITY_QUERY = """
SELECT m.memory_id, m.text, m.subject, m.attribute, m.value, m.context,
       m.valid_from, m.valid_until, m.created_at, m.expired_at,
       m.source_id, s.source_type, s.source_ref,
       s.trust_score, s.event_date, s.received_at,
       m.recorded_at,
       {SUPPORTING_SOURCES_PROJECTION}
FROM memories AS m
JOIN source_records AS s ON s.source_id = m.source_id
WHERE m.subject_normalized = lower(btrim(%s))
  AND m.fact_kind = 'property'
  AND m.valid_from <= %s
  AND (m.valid_until IS NULL OR m.valid_until > %s)
ORDER BY m.memory_id
LIMIT %s
""".format(SUPPORTING_SOURCES_PROJECTION=SUPPORTING_SOURCES_PROJECTION)

ACTIVE_ATTRIBUTE_QUERY = """
SELECT m.memory_id, m.text, m.subject, m.attribute, m.value, m.context,
       m.valid_from, m.valid_until, m.created_at, m.expired_at,
       m.source_id, s.source_type, s.source_ref,
       s.trust_score, s.event_date, s.received_at,
       m.recorded_at,
       {SUPPORTING_SOURCES_PROJECTION}
FROM memories AS m
JOIN source_records AS s ON s.source_id = m.source_id
WHERE m.attribute = %s
  AND m.fact_kind = 'property'
  AND m.valid_from <= %s
  AND (m.valid_until IS NULL OR m.valid_until > %s)
ORDER BY m.memory_id
LIMIT %s
""".format(SUPPORTING_SOURCES_PROJECTION=SUPPORTING_SOURCES_PROJECTION)


def active_semantic_query(limit: int) -> str:
    if limit <= 0:
        raise ValueError("limit must be greater than zero")
    return """
    WITH query_embedding AS (SELECT %s::vector AS embedding)
    SELECT m.memory_id, m.text, m.subject, m.attribute, m.value, m.context,
           m.valid_from, m.valid_until, m.created_at, m.expired_at,
           m.source_id, s.source_type, s.source_ref,
           s.trust_score, s.event_date, s.received_at,
           m.recorded_at,
           {SUPPORTING_SOURCES_PROJECTION},
           e.embedding <=> query_embedding.embedding AS cosine_distance
    FROM memories AS m
    JOIN memory_embeddings AS e ON e.memory_id = m.memory_id
    JOIN source_records AS s ON s.source_id = m.source_id
    CROSS JOIN query_embedding
    WHERE m.valid_from <= %s
      AND m.fact_kind = 'property'
      AND (m.valid_until IS NULL OR m.valid_until > %s)
    ORDER BY e.embedding <=> query_embedding.embedding
    LIMIT %s
    """.format(SUPPORTING_SOURCES_PROJECTION=SUPPORTING_SOURCES_PROJECTION)
