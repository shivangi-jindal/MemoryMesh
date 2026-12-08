from types import MappingProxyType
from typing import Mapping


DEFAULT_SOURCE_TRUST_SCORES = MappingProxyType({
    "direct_user": 0.95,
    "system_inference": 0.70,
    "third_party": 0.50,
})


class SourceTrustPolicy:
    """Central configurable mapping from source type to default trust."""

    def __init__(self, scores: Mapping[str, float] | None = None):
        self._scores = dict(DEFAULT_SOURCE_TRUST_SCORES if scores is None else scores)
        for source_type, score in self._scores.items():
            if not source_type or not isinstance(source_type, str):
                raise ValueError("Source trust policy keys must be non-empty strings")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
                raise ValueError(f"Trust score for {source_type!r} must be between 0 and 1")

    @property
    def scores(self) -> Mapping[str, float]:
        return MappingProxyType(self._scores)

    def score_for(self, source_type: str) -> float | None:
        return self._scores.get(source_type)


DEFAULT_SOURCE_TRUST_POLICY = SourceTrustPolicy()
