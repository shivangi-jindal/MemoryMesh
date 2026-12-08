from dataclasses import dataclass
from datetime import datetime, timezone

from memorymesh.retrieval.schemas import MemoryRecord, RankedCandidate


@dataclass(frozen=True)
class RankingWeights:
    """Configurable relevance weights; defaults favor exact identity matches."""

    entity: float = 0.45
    attribute: float = 0.25
    semantic: float = 0.20
    context: float = 0.10

    def __post_init__(self):
        if min(self.entity, self.attribute, self.semantic, self.context) < 0:
            raise ValueError("Ranking weights cannot be negative")
        if abs(self.entity + self.attribute + self.semantic + self.context - 1.0) > 1e-9:
            raise ValueError("Ranking weights must sum to 1.0")


class CandidateRanker:
    """Calculates relevance metadata and orders candidates by temporal recency."""

    def __init__(self, weights: RankingWeights | None = None):
        self.weights = weights or RankingWeights()

    @staticmethod
    def _context_match(incoming: dict[str, str], existing: dict[str, str]) -> str:
        shared = set(incoming) & set(existing)
        if not shared:
            return "unknown"
        return "match" if all(incoming[key].casefold() == existing[key].casefold() for key in shared) else "mismatch"

    @staticmethod
    def _timestamp_key(value: datetime | None) -> float:
        if value is None:
            return float("-inf")
        if value.tzinfo is None or value.utcoffset() is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).timestamp()

    def rank(self, incoming, merged_candidates: list[dict]) -> list[RankedCandidate]:
        ranked: list[RankedCandidate] = []
        for candidate in merged_candidates:
            memory: MemoryRecord = candidate["memory"]
            entity_match = memory.subject.casefold() == incoming.subject.casefold()
            attribute_match = memory.attribute.casefold() == incoming.attribute.casefold()
            distance = candidate["cosine_distance"]
            similarity = max(0.0, min(1.0, 1.0 - distance)) if distance is not None else 0.0
            context = self._context_match(incoming.context, memory.context)
            context_score = {"match": 1.0, "unknown": 0.5, "mismatch": 0.0}[context]
            score = (
                self.weights.entity * float(entity_match)
                + self.weights.attribute * float(attribute_match)
                + self.weights.semantic * similarity
                + self.weights.context * context_score
            )
            ranked.append(RankedCandidate(
                memory=memory,
                matched_by=candidate["matched_by"],
                semantic_similarity=similarity,
                context_match=context,
                relevance_score=score,
            ))
        return sorted(
            ranked,
            key=lambda item: (
                -self._timestamp_key(item.memory.valid_from),
                -self._timestamp_key(item.memory.recorded_at),
                item.memory.memory_id,
            ),
        )
