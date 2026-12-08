import json
from datetime import datetime, timezone

from memorymesh.query_retrieval.queries import STRUCTURED_QUERY, semantic_query
from memorymesh.query_retrieval.schemas import QueryCandidate, RetrievalQuery
from memorymesh.retrieval.schemas import MemoryRecord


class QueryCandidateRetriever:
    """Read-only structured and vector retrieval with identical filters."""

    def __init__(self, database, candidate_limit: int = 100):
        if candidate_limit <= 0:
            raise ValueError("candidate_limit must be greater than zero")
        self.database = database
        self.candidate_limit = candidate_limit

    def retrieve(self, query: RetrievalQuery, question_embedding: list[float]) -> list[QueryCandidate]:
        if not question_embedding:
            raise ValueError("A query embedding is required for semantic retrieval")
        dimension = self.database.get_embedding_dimension()
        if len(question_embedding) != dimension:
            raise ValueError(f"Question embedding has {len(question_embedding)} values; database expects {dimension}")

        context_json = json.dumps(query.context or {}, ensure_ascii=False)
        common = (
            context_json,
            query.entity, query.entity,
            query.attribute, query.attribute,
            query.reference_time, query.intent.value == "HISTORY", query.reference_time,
        )
        # Structured search is bounded by the requested entity/attribute in
        # PostgreSQL and returns every matching row for reliable ambiguity
        # detection. With neither criterion known, skip this path rather than
        # loading a broad table scan into application memory.
        structured_rows = (
            self.database.fetch_all(STRUCTURED_QUERY, common)
            if query.entity or query.attribute
            else []
        )
        semantic_rows = self.database.fetch_all(
            semantic_query(self.candidate_limit),
            (question_embedding, context_json, query.entity, query.entity,
             query.attribute, query.attribute,
             query.reference_time, query.intent.value == "HISTORY", query.reference_time,
             self.candidate_limit),
        )

        merged: dict[str, dict] = {}
        for row in structured_rows:
            self._merge_row(merged, row, "structured", None, query)
        for row in semantic_rows:
            row = dict(row)
            distance = float(row.pop("cosine_distance"))
            self._merge_row(merged, row, "semantic", max(0.0, min(1.0, 1.0 - distance)), query)

        candidates = [
            QueryCandidate(
                memory=value["memory"],
                matched_by=sorted(value["matched_by"]),
                semantic_similarity=value["semantic_similarity"],
            )
            for value in merged.values()
        ]
        return sorted(candidates, key=lambda item: (
            -int("structured" in item.matched_by),
            -(item.semantic_similarity if item.semantic_similarity is not None else -1.0),
            -self._timestamp_key(item.memory.valid_from),
            item.memory.memory_id,
        ))

    @staticmethod
    def _merge_row(merged: dict, row: dict, channel: str, similarity: float | None, query: RetrievalQuery) -> None:
        row = dict(row)
        memory = MemoryRecord.model_validate(row)
        if not QueryCandidateRetriever._matches_query(memory, query):
            return
        item = merged.setdefault(memory.memory_id, {
            "memory": memory,
            "matched_by": set(),
            "semantic_similarity": None,
        })
        item["matched_by"].add(channel)
        if similarity is not None and (
            item["semantic_similarity"] is None or similarity > item["semantic_similarity"]
        ):
            item["semantic_similarity"] = similarity

    @staticmethod
    def _matches_query(memory: MemoryRecord, query: RetrievalQuery) -> bool:
        """Defensive post-filter: neither channel can bypass the shared criteria."""
        reference = query.reference_time.astimezone(timezone.utc)
        valid_from = memory.valid_from
        if valid_from is None or valid_from.tzinfo is None or valid_from.utcoffset() is None:
            return False
        valid_from = valid_from.astimezone(timezone.utc)
        if valid_from > reference:
            return False
        if query.intent.value != "HISTORY":
            if memory.valid_until is not None:
                valid_until = memory.valid_until
                if valid_until.tzinfo is None or valid_until.utcoffset() is None:
                    return False
                if valid_until.astimezone(timezone.utc) <= reference:
                    return False
        if query.entity and memory.subject.strip().casefold() != query.entity.strip().casefold():
            return False
        if query.attribute and memory.attribute.casefold() != query.attribute.casefold():
            return False
        stored_context = {key.casefold(): value.strip().casefold() for key, value in memory.context.items()}
        return all(
            stored_context.get(key.casefold()) == value.strip().casefold()
            for key, value in (query.context or {}).items()
        )

    @staticmethod
    def _timestamp_key(value) -> float:
        if value is None or value.tzinfo is None or value.utcoffset() is None:
            return float("-inf")
        return value.astimezone(timezone.utc).timestamp()
