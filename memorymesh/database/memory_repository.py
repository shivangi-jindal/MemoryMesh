import json
import hashlib
from datetime import date, datetime, time, timezone
from struct import pack, unpack
from typing import Sequence
from uuid import uuid4

from memorymesh.database.connection import PostgresConnection
from memorymesh.database.entity_identity import canonical_entity_name, normalize_entity_name
from memorymesh.schemas.memory import (
    ExtractedFactWithEmbedding,
    FactCertainty,
    ReviewItem,
    UnstructuredReviewSnapshot,
    UncertainFactReview,
)
from memorymesh.schemas.relationship import AcceptedRelationship, RelationshipReviewSnapshot
from memorymesh.schemas.source import SourceRecord


class InvalidMemoryIntervalError(ValueError):
    """A requested write would create an invalid real-world validity interval."""


class PostgresMemoryRepository:
    """Step 6 writer for facts already accepted by the Decision Engine."""

    INSERT_SOURCE = """
    INSERT INTO source_records (source_id, source_type, source_ref, trust_score, event_date, received_at)
    VALUES (%s, %s, %s, %s, %s, %s)
    ON CONFLICT (source_id) DO NOTHING
    """
    LOCK_MEMORY_ID = "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))"
    LOCK_TIMELINE = "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))"
    SELECT_TIMELINE = """
    SELECT memory_id, valid_from, valid_until, expired_at
    FROM memories
    WHERE subject_normalized = %s AND attribute = %s AND context = %s
      AND valid_from IS NOT NULL AND fact_kind = 'property'
    ORDER BY valid_from, memory_id
    FOR UPDATE
    """
    SELECT_EXISTING_OPERATION = """
    SELECT m.memory_id, m.text, m.subject, m.attribute, m.value, m.context, m.fact_kind,
           m.valid_from, m.valid_until, m.created_at, m.expired_at, m.source_id,
           s.source_type AS source_type, s.source_ref AS source_ref,
           s.trust_score AS trust_score, s.event_date AS event_date,
           s.received_at AS received_at,
           e.embedding AS stored_embedding
    FROM memories AS m
    JOIN source_records AS s ON s.source_id = m.source_id
    LEFT JOIN memory_embeddings AS e ON e.memory_id = m.memory_id
    WHERE m.memory_id = %s
    FOR UPDATE OF m
    """
    SELECT_SOURCE = """
    SELECT source_type, source_ref, trust_score, event_date, received_at
    FROM source_records
    WHERE source_id = %s
    FOR UPDATE
    """
    SELECT_MEMORY_FOR_SOURCE_ATTACHMENT = """
    SELECT memory_id
    FROM memories
    WHERE memory_id = %s
    FOR UPDATE
    """
    INSERT_MEMORY_SOURCE = """
    INSERT INTO memory_sources (memory_id, source_id)
    VALUES (%s, %s)
    ON CONFLICT (memory_id, source_id) DO NOTHING
    """
    INSERT_ENTITY = """
    INSERT INTO entities (entity_id, canonical_name, normalized_name)
    VALUES (%s, %s, %s)
    ON CONFLICT (normalized_name) DO NOTHING
    """
    SELECT_ENTITY = """
    SELECT entity_id, canonical_name, normalized_name
    FROM entities
    WHERE normalized_name = %s
    FOR UPDATE
    """
    SELECT_RELATIONSHIP_FOR_MEMORY = """
    SELECT relationship_id, source_entity_id, predicate, target_entity_id, memory_id
    FROM memory_relationships
    WHERE memory_id = %s
    FOR UPDATE
    """
    INSERT_RELATIONSHIP = """
    INSERT INTO memory_relationships (
        relationship_id, source_entity_id, predicate, target_entity_id, memory_id
    ) VALUES (%s, %s, %s, %s, %s)
    """
    SELECT_REPLACEMENTS = """
    SELECT superseded_memory_id
    FROM memory_replacements
    WHERE new_memory_id = %s
    """
    SELECT_SUPERSEDED = """
    SELECT memory_id, subject_normalized, attribute, context, valid_from, valid_until, expired_at
    FROM memories
    WHERE memory_id = ANY(%s) AND expired_at IS NULL
      AND fact_kind = 'property'
    FOR UPDATE
    """
    CLOSE_MEMORIES = """
    UPDATE memories SET valid_until = %s, expired_at = %s
    WHERE memory_id = %s AND expired_at IS NULL
    """
    INSERT_MEMORY = """
    INSERT INTO memories (
        memory_id, text, subject, attribute, value, context, valid_from,
        valid_until, created_at, expired_at, source_id, fact_kind
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NULL, %s, %s)
    """
    INSERT_EMBEDDING = """
    INSERT INTO memory_embeddings (memory_id, embedding)
    VALUES (%s, %s)
    """
    INSERT_REPLACEMENT = """
    INSERT INTO memory_replacements (new_memory_id, superseded_memory_id)
    VALUES (%s, %s)
    """
    INSERT_REVIEW = """
    INSERT INTO memory_reviews (review_id, source_id, fact, reason)
    VALUES (%s, %s, %s, %s)
    ON CONFLICT (review_id) DO NOTHING
    """
    SELECT_REVIEW = """
    SELECT review_id, source_id, fact, reason, status
    FROM memory_reviews
    WHERE review_id = %s
    FOR UPDATE
    """
    LIST_PENDING_REVIEWS = """
    SELECT r.review_id, r.source_id, r.fact, r.reason, r.status,
           s.source_type, s.source_ref, s.trust_score, s.event_date, s.received_at
    FROM memory_reviews AS r
    JOIN source_records AS s ON s.source_id = r.source_id
    WHERE r.status = 'PENDING'
    ORDER BY r.review_id
    """

    def __init__(self, database: PostgresConnection):
        self.database = database

    @staticmethod
    def _timestamp(value: str | datetime | None) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, date):
            parsed = datetime.combine(value, time.min)
        else:
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError:
                parsed = datetime.combine(date.fromisoformat(value), time.min)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _float32(value: float) -> float:
        """Canonicalize a scalar to pgvector's stored float32 representation."""
        return unpack("!f", pack("!f", float(value)))[0]

    @classmethod
    def _same_vector(cls, stored, requested: Sequence[float]) -> bool:
        if stored is None:
            return False
        try:
            stored_values = list(stored)
        except TypeError:
            return False
        return len(stored_values) == len(requested) and all(
            cls._float32(left) == cls._float32(right)
            for left, right in zip(stored_values, requested)
        )

    @classmethod
    def _operation_matches(
        cls,
        row,
        source: SourceRecord,
        accepted_fact: ExtractedFactWithEmbedding,
        *,
        expected_valid_until: datetime | None,
    ) -> bool:
        fact = accepted_fact.fact
        requested_event_date = date.fromisoformat(source.event_date)
        return (
            row["fact_kind"] == "property"
            and row["text"] == fact.text
            and row["subject"] == fact.subject
            and row["attribute"] == fact.attribute
            and row["value"] == fact.value
            and row["context"] == fact.context
            and cls._timestamp(row["valid_from"]) == cls._timestamp(fact.valid_from)
            and cls._timestamp(row["valid_until"]) == expected_valid_until
            and cls._timestamp(row["created_at"]) == cls._timestamp(source.received_at)
            and row["source_id"] == fact.source_id
            and row["source_type"] == source.source_type
            and row["source_ref"] == source.source_ref
            and row["trust_score"] == source.trust_score
            and row["event_date"] == requested_event_date
            and cls._timestamp(row["received_at"]) == cls._timestamp(source.received_at)
            and cls._same_vector(row["stored_embedding"], accepted_fact.embedding or ())
        )

    @classmethod
    def _timeline_valid_until(
        cls,
        fact_valid_from: datetime | None,
        fact_valid_until: datetime | None,
        timeline_rows,
        *,
        memory_id: str,
        superseded_ids: set[str],
    ) -> datetime | None:
        """Resolve an open-ended fact to the next known start without overlaps.

        Existing intervals being explicitly superseded are excluded because
        their end is closed atomically at the incoming fact's start.
        """
        if fact_valid_from is None:
            return fact_valid_until

        all_entries = []
        for row in timeline_rows:
            existing_id = row["memory_id"]
            if existing_id == memory_id:
                continue
            start = cls._timestamp(row.get("valid_from"))
            end = cls._timestamp(row.get("valid_until"))
            if start is not None:
                all_entries.append((existing_id, start, end))

        same_start = [entry for entry in all_entries if entry[1] == fact_valid_from]
        if same_start:
            ids = ", ".join(entry[0] for entry in same_start)
            raise InvalidMemoryIntervalError(
                f"A memory already exists with this effective start ({ids}); review required"
            )

        entries = [entry for entry in all_entries if entry[0] not in superseded_ids]

        next_start = min(
            (start for _existing_id, start, _end in entries if start > fact_valid_from),
            default=None,
        )
        effective_until = fact_valid_until
        if next_start is not None:
            if effective_until is None:
                effective_until = next_start
            elif effective_until > next_start:
                raise InvalidMemoryIntervalError(
                    "Incoming validity overlaps a later stored memory; review required"
                )

        # Do not add a second active assertion over an existing interval unless
        # Step 4 explicitly selected that exact memory for replacement.
        for existing_id, start, end in entries:
            overlaps = (effective_until is None or start < effective_until) and (
                end is None or fact_valid_from < end
            )
            if overlaps:
                raise InvalidMemoryIntervalError(
                    f"Incoming validity overlaps stored memory {existing_id}; review required"
                )
        return effective_until

    def _ensure_source(self, connection, source: SourceRecord, source_event_date: date) -> None:
        connection.execute(self.INSERT_SOURCE, (
            source.source_id,
            source.source_type,
            source.source_ref,
            source.trust_score,
            source_event_date,
            source.received_at,
        ))
        stored_source = connection.execute(self.SELECT_SOURCE, (source.source_id,)).fetchone()
        if stored_source is None or (
            stored_source["source_type"] != source.source_type
            or stored_source["source_ref"] != source.source_ref
            or stored_source["trust_score"] != source.trust_score
            or stored_source["event_date"] != source_event_date
            or self._timestamp(stored_source["received_at"]) != self._timestamp(source.received_at)
        ):
            raise ValueError(f"Source ID {source.source_id} already exists with different stored data")

    def store_for_review(self, source: SourceRecord, review_item: ReviewItem) -> str:
        """Persist a review-required snapshot without creating memory or embedding rows."""
        fact = review_item.fact_snapshot
        relationship = review_item.relationship_snapshot
        if fact is not None and relationship is not None:
            raise ValueError("A review item cannot contain both a property and relationship snapshot")
        if review_item.source_id != source.source_id:
            raise ValueError("Review fact, review item, and source record must share source_id")
        if fact is None:
            if relationship is not None:
                if review_item.text != relationship.text:
                    raise ValueError("ReviewItem.text must match the relationship snapshot text")
                fact_snapshot = RelationshipReviewSnapshot(
                    source_id=source.source_id,
                    **relationship.model_dump(mode="python"),
                ).model_dump(mode="json")
                review_identity = json.dumps(fact_snapshot, sort_keys=True, separators=(",", ":"))
                review_id = "R-" + hashlib.sha256(review_identity.encode("utf-8")).hexdigest()[:24]
            else:
                snapshot = UnstructuredReviewSnapshot(
                    text=review_item.text,
                    source_id=source.source_id,
                )
                fact_snapshot = snapshot.model_dump(mode="json")
                review_id = "R-" + hashlib.sha256(
                    f"{source.source_id}\0{review_item.text}".encode("utf-8")
                ).hexdigest()[:24]
        else:
            if review_item.text != fact.text:
                raise ValueError("ReviewItem.text must match the original fact snapshot text")
            if source.source_id != fact.source_id:
                raise ValueError("Review fact, review item, and source record must share source_id")
            fact_snapshot = fact.model_dump(mode="json")
            review_id = fact.memory_id

        from psycopg.types.json import Jsonb

        source_event_date = date.fromisoformat(source.event_date)
        with self.database.connect() as connection:
            self._ensure_source(connection, source, source_event_date)
            connection.execute(self.INSERT_REVIEW, (
                review_id,
                source.source_id,
                Jsonb(fact_snapshot),
                review_item.reason,
            ))
            stored = connection.execute(self.SELECT_REVIEW, (review_id,)).fetchone()
            if stored is None or (
                stored["source_id"] != source.source_id
                or stored["fact"] != fact_snapshot
                or stored["reason"] != review_item.reason
            ):
                raise ValueError(f"Review ID {review_id} already exists with different review data")
        return review_id

    def _resolve_entity(self, connection, name: str) -> tuple[str, str]:
        canonical = canonical_entity_name(name)
        normalized = normalize_entity_name(name)
        connection.execute(self.INSERT_ENTITY, (f"E-{uuid4().hex}", canonical, normalized))
        row = connection.execute(self.SELECT_ENTITY, (normalized,)).fetchone()
        if row is None:
            raise RuntimeError("Entity creation or exact-name resolution did not return a row")
        return row["entity_id"], row["canonical_name"]

    @staticmethod
    def _relationship_memory_matches(row, source: SourceRecord, accepted: AcceptedRelationship,
                                     subject: str, target: str, valid_from: datetime,
                                     valid_until: datetime | None) -> bool:
        claim = accepted.claim
        return (
            row["fact_kind"] == "relationship"
            and row["text"] == claim.text
            and row["subject"] == subject
            and row["attribute"] == claim.predicate
            and row["value"] == target
            and row["context"] == claim.context
            and PostgresMemoryRepository._timestamp(row["valid_from"]) == valid_from
            and PostgresMemoryRepository._timestamp(row["valid_until"]) == valid_until
            and PostgresMemoryRepository._timestamp(row["created_at"]) == PostgresMemoryRepository._timestamp(source.received_at)
            and PostgresMemoryRepository._timestamp(row["expired_at"]) is None
            and row["source_id"] == source.source_id
            and row["stored_embedding"] is None
        )

    def store_accepted_relationship(
        self,
        source: SourceRecord,
        accepted: AcceptedRelationship,
    ) -> str:
        """Persist one explicitly accepted relationship and its evidence atomically.

        This is a separate typed entry point on the same repository/transaction
        boundary. It deliberately does not apply property single-value timeline
        collision or replacement rules.
        """
        claim = accepted.claim
        if claim.certainty != FactCertainty.CONFIRMED:
            raise ValueError("Uncertain relationships cannot be stored as active graph assertions")
        if not claim.valid_from:
            raise InvalidMemoryIntervalError(
                "A relationship with unknown valid_from must remain in review"
            )
        valid_from = self._timestamp(claim.valid_from)
        valid_until = self._timestamp(claim.valid_until)
        if valid_until is not None and valid_until < valid_from:
            raise InvalidMemoryIntervalError("Relationship valid_until precedes valid_from")
        source_entity_name = canonical_entity_name(claim.source_entity)
        target_entity_name = canonical_entity_name(claim.target_entity)
        predicate = " ".join(claim.predicate.split())
        if not predicate:
            raise ValueError("Relationship predicate must not be blank")
        source_event_date = date.fromisoformat(source.event_date)
        from psycopg.types.json import Jsonb

        with self.database.connect() as connection:
            connection.execute(self.LOCK_MEMORY_ID, (accepted.memory_id,))
            self._ensure_source(connection, source, source_event_date)
            source_entity_id, source_entity_name = self._resolve_entity(connection, source_entity_name)
            target_entity_id, target_entity_name = self._resolve_entity(connection, target_entity_name)

            existing = connection.execute(
                self.SELECT_EXISTING_OPERATION, (accepted.memory_id,)
            ).fetchone()
            if existing is not None:
                if not self._relationship_memory_matches(
                    existing, source, accepted, source_entity_name,
                    target_entity_name, valid_from, valid_until,
                ):
                    raise ValueError(
                        f"Memory ID {accepted.memory_id} already exists with different relationship data"
                    )
                edge = connection.execute(
                    self.SELECT_RELATIONSHIP_FOR_MEMORY, (accepted.memory_id,)
                ).fetchone()
                if edge is None or (
                    edge["relationship_id"] != accepted.relationship_id
                    or edge["source_entity_id"] != source_entity_id
                    or edge["predicate"] != predicate
                    or edge["target_entity_id"] != target_entity_id
                ):
                    raise ValueError(
                        f"Memory ID {accepted.memory_id} already exists with different relationship linkage"
                    )
                connection.execute(self.INSERT_MEMORY_SOURCE, (accepted.memory_id, source.source_id))
                return accepted.memory_id

            connection.execute(self.INSERT_MEMORY, (
                accepted.memory_id,
                claim.text,
                source_entity_name,
                predicate,
                target_entity_name,
                Jsonb(claim.context),
                valid_from,
                valid_until,
                self._timestamp(source.received_at),
                source.source_id,
                "relationship",
            ))
            connection.execute(self.INSERT_MEMORY_SOURCE, (accepted.memory_id, source.source_id))
            connection.execute(self.INSERT_RELATIONSHIP, (
                accepted.relationship_id,
                source_entity_id,
                predicate,
                target_entity_id,
                accepted.memory_id,
            ))
        return accepted.memory_id

    def attach_source(self, memory_id: str, source: SourceRecord) -> str:
        """Attach additional provenance to an existing canonical memory.

        This records source support only. It does not change the memory's
        original source_id, trust baseline, validity, or embedding.
        """
        source_event_date = date.fromisoformat(source.event_date)
        with self.database.connect() as connection:
            memory = connection.execute(
                self.SELECT_MEMORY_FOR_SOURCE_ATTACHMENT, (memory_id,)
            ).fetchone()
            if memory is None:
                raise ValueError(f"Cannot attach source to missing memory {memory_id}")
            self._ensure_source(connection, source, source_event_date)
            connection.execute(self.INSERT_MEMORY_SOURCE, (memory_id, source.source_id))
        return memory_id

    def list_pending_reviews(self) -> list[UncertainFactReview]:
        with self.database.connect() as connection:
            rows = connection.execute(self.LIST_PENDING_REVIEWS, ()).fetchall()
        return [UncertainFactReview.model_validate(row) for row in rows]

    def store_accepted(
        self,
        source: SourceRecord,
        accepted_fact: ExtractedFactWithEmbedding,
        *,
        supersedes: Sequence[str] = (),
        effective_at: datetime | None = None,
    ) -> str:
        """Persist an accepted fact and vector atomically; never called by retrieval.

        `supersedes` must contain the active memory IDs selected by the Decision
        Engine. Their history is retained by closing `valid_until`, not deleting.
        """
        fact = accepted_fact.fact
        if fact.certainty != FactCertainty.CONFIRMED:
            raise ValueError("Uncertain facts cannot be stored as active memories")
        if fact.expired_at is not None:
            raise ValueError("A newly accepted memory must have expired_at=None")
        vector = accepted_fact.embedding
        if not vector:
            raise ValueError("An accepted fact must carry its Step 1 embedding")
        if source.source_id != fact.source_id:
            raise ValueError("SourceRecord.source_id must match the accepted fact's source_id")
        actual_dimension = self.database.get_embedding_dimension()
        if len(vector) != actual_dimension:
            raise ValueError(
                f"Embedding has {len(vector)} values; database expects {actual_dimension}"
            )

        from psycopg.types.json import Jsonb

        source_event_date = date.fromisoformat(source.event_date)
        fact_valid_from = self._timestamp(fact.valid_from)
        fact_valid_until = self._timestamp(fact.valid_until)
        created_at = self._timestamp(source.received_at)
        if fact.created_at is not None and self._timestamp(fact.created_at) != created_at:
            raise ValueError("Extracted fact created_at must match SourceRecord.received_at")
        if fact_valid_from is not None and fact_valid_until is not None and fact_valid_until < fact_valid_from:
            raise InvalidMemoryIntervalError(
                "Incoming valid_until precedes valid_from; review the fact's temporal interval"
            )
        transition_at = (
            fact_valid_from
            or self._timestamp(effective_at)
            or created_at
        )
        subject_normalized = fact.subject.strip().lower()
        superseded_ids = list(dict.fromkeys(supersedes))
        superseded_id_set = set(superseded_ids)

        with self.database.connect() as connection:
            # Serialize attempts for the same incoming memory ID, including the
            # case where the row does not exist yet and therefore cannot be row-locked.
            connection.execute(self.LOCK_MEMORY_ID, (fact.memory_id,))

            # Serialize timeline edits for the same entity/property/context,
            # including when no row exists yet for a concurrent first insert.
            timeline_key = json.dumps(
                [subject_normalized, fact.attribute, fact.context],
                sort_keys=True,
                separators=(",", ":"),
            )
            connection.execute(self.LOCK_TIMELINE, (timeline_key,))
            timeline_rows = connection.execute(
                self.SELECT_TIMELINE,
                (subject_normalized, fact.attribute, Jsonb(fact.context)),
            ).fetchall()
            effective_valid_until = self._timeline_valid_until(
                fact_valid_from,
                fact_valid_until,
                timeline_rows,
                memory_id=fact.memory_id,
                superseded_ids=superseded_id_set,
            )

            existing = connection.execute(
                self.SELECT_EXISTING_OPERATION, (fact.memory_id,)
            ).fetchone()
            if existing is not None:
                if not self._operation_matches(
                    existing,
                    source,
                    accepted_fact,
                    expected_valid_until=effective_valid_until,
                ):
                    raise ValueError(
                        f"Memory ID {fact.memory_id} already exists with different stored data"
                    )
                existing_links = {
                    row["superseded_memory_id"]
                    for row in connection.execute(
                        self.SELECT_REPLACEMENTS, (fact.memory_id,)
                    ).fetchall()
                }
                if existing_links != set(superseded_ids):
                    raise ValueError(
                        f"Memory ID {fact.memory_id} already exists with different replacement targets"
                    )
                self._ensure_source(connection, source, source_event_date)
                connection.execute(self.INSERT_MEMORY_SOURCE, (fact.memory_id, source.source_id))
                return fact.memory_id

            self._ensure_source(connection, source, source_event_date)

            if superseded_ids:
                current_rows = connection.execute(self.SELECT_SUPERSEDED, (superseded_ids,)).fetchall()
                found_ids = {row["memory_id"] for row in current_rows}
                if found_ids != set(superseded_ids):
                    raise ValueError("Every superseded memory must exist and still be active")
                for row in current_rows:
                    if row["subject_normalized"] != subject_normalized or row["attribute"] != fact.attribute:
                        raise ValueError("A replacement can only close memories with the same subject and attribute")
                    if row["context"] != fact.context:
                        raise ValueError("A replacement can only close memories in the same context")
                recorded_now = datetime.now(timezone.utc)
                # A future replacement is scheduled by its validity boundary.
                # Marking the old memory expired at ingestion time would make
                # its lifecycle disagree with valid_until and prevent another
                # correction before the scheduled boundary takes effect.
                replacement_expired_at = max(recorded_now, transition_at)
                for row in current_rows:
                    old_start = self._timestamp(row.get("valid_from"))
                    old_end = self._timestamp(row.get("valid_until"))
                    old_expired_at = self._timestamp(row.get("expired_at"))
                    closed_until = min(old_end, transition_at) if old_end is not None else transition_at
                    if old_start is not None and closed_until < old_start:
                        raise InvalidMemoryIntervalError(
                            f"Replacing memory {row['memory_id']} would set valid_until before its valid_from; review required"
                        )
                    # Preserve an earlier already-scheduled lifecycle boundary.
                    expired_at = (
                        min(old_expired_at, replacement_expired_at)
                        if old_expired_at is not None
                        else replacement_expired_at
                    )
                    update_cursor = connection.execute(
                        self.CLOSE_MEMORIES,
                        (closed_until, expired_at, row["memory_id"]),
                    )
                    if update_cursor.rowcount != 1:
                        raise ValueError(f"Could not close selected active memory {row['memory_id']}")

            connection.execute(self.INSERT_MEMORY, (
                fact.memory_id,
                fact.text,
                fact.subject,
                fact.attribute,
                fact.value,
                Jsonb(fact.context),
                fact_valid_from,
                effective_valid_until,
                created_at,
                fact.source_id,
                "property",
            ))
            connection.execute(self.INSERT_EMBEDDING, (fact.memory_id, vector))
            connection.execute(self.INSERT_MEMORY_SOURCE, (fact.memory_id, source.source_id))
            for superseded_id in superseded_ids:
                connection.execute(self.INSERT_REPLACEMENT, (fact.memory_id, superseded_id))
        return fact.memory_id
