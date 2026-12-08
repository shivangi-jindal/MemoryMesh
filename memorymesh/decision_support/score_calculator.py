import math
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from enum import StrEnum
from typing import Any

from memorymesh.decision_support.attribute_decay_policy import (
    AttributeDecayPolicy,
    DecayMode,
)


class ScoreStatus(StrEnum):
    AVAILABLE = "available"
    MISSING_TRUST = "missing_trust"
    MISSING_TIMESTAMP = "missing_timestamp"
    UNKNOWN_ATTRIBUTE = "unknown_attribute"
    FUTURE_TIMESTAMP = "future_timestamp"


@dataclass(frozen=True)
class ScoreResult:
    score: float | None
    status: ScoreStatus
    source_trust: float | None
    attribute: str | None = None
    decay_mode: DecayMode | None = None
    half_life_days: float | None = None
    age_days: float | None = None
    timestamp_used: datetime | None = None
    timestamp_field: str | None = None


class ScoreCalculator:
    """Calculates evidence scores only; it never selects a memory action."""

    def __init__(self, policy: AttributeDecayPolicy | None = None):
        self.policy = policy or AttributeDecayPolicy()

    @staticmethod
    def _validate_trust(value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("source_trust must be a finite number between 0 and 1")
        return float(value)

    @staticmethod
    def _get(record: Any, field: str):
        if isinstance(record, dict):
            return record.get(field)
        return getattr(record, field, None)

    @staticmethod
    def _aware(value: datetime, field: str) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{field} must be timezone-aware")
        return value.astimezone(timezone.utc)

    @classmethod
    def _parse_timestamp(cls, value: Any, field: str) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            return cls._aware(value, field)
        if isinstance(value, date):
            # DATE values have no timezone; MemoryMesh interprets date-only values
            # as midnight UTC to keep score calculations deterministic.
            return datetime.combine(value, time.min, tzinfo=timezone.utc)
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError:
                try:
                    date_value = date.fromisoformat(value)
                except ValueError as exc:
                    raise ValueError(f"{field} must be an ISO date or datetime") from exc
                return datetime.combine(date_value, time.min, tzinfo=timezone.utc)
            return cls._aware(parsed, field)
        raise ValueError(f"{field} must be a date, datetime, ISO string, or None")

    def calculate_new(self, source_or_trust: Any) -> ScoreResult:
        """A new fact's score is its source trust, with no age decay."""
        trust = self._validate_trust(
            source_or_trust if isinstance(source_or_trust, (float, int)) or source_or_trust is None
            else self._get(source_or_trust, "trust_score")
        )
        if trust is None:
            return ScoreResult(score=None, status=ScoreStatus.MISSING_TRUST, source_trust=None)
        return ScoreResult(score=trust, status=ScoreStatus.AVAILABLE, source_trust=trust)

    def calculate_old(
        self,
        memory: Any,
        *,
        source_trust: float | None = None,
        as_of: datetime | None = None,
    ) -> ScoreResult:
        """Calculate an existing memory's trust score after attribute decay.

        Uses `valid_from`, falling back to `recorded_at`. An unknown policy,
        absent trust, absent timestamp, or future timestamp is returned as an
        explicit status with no score; none are silently replaced by zero.
        """
        attribute_value = self._get(memory, "attribute")
        attribute = attribute_value if isinstance(attribute_value, str) else ""
        resolution = self.policy.resolve(attribute)
        trust_value = source_trust if source_trust is not None else self._get(memory, "trust_score")
        trust = self._validate_trust(trust_value)

        if resolution.mode == DecayMode.UNCONFIGURED:
            return ScoreResult(
                score=None, status=ScoreStatus.UNKNOWN_ATTRIBUTE, source_trust=trust,
                attribute=resolution.attribute, decay_mode=resolution.mode,
            )
        if trust is None:
            return ScoreResult(
                score=None, status=ScoreStatus.MISSING_TRUST, source_trust=None,
                attribute=resolution.attribute, decay_mode=resolution.mode,
                half_life_days=resolution.half_life_days,
            )
        if resolution.mode == DecayMode.NO_DECAY:
            return ScoreResult(
                score=trust, status=ScoreStatus.AVAILABLE, source_trust=trust,
                attribute=resolution.attribute, decay_mode=resolution.mode,
            )

        timestamp_value = self._get(memory, "valid_from")
        timestamp_field = "valid_from"
        if timestamp_value is None:
            timestamp_value = self._get(memory, "recorded_at")
            timestamp_field = "recorded_at"
        timestamp = self._parse_timestamp(timestamp_value, timestamp_field)
        if timestamp is None:
            return ScoreResult(
                score=None, status=ScoreStatus.MISSING_TIMESTAMP, source_trust=trust,
                attribute=resolution.attribute, decay_mode=resolution.mode,
                half_life_days=resolution.half_life_days,
            )

        now = self._aware(as_of, "as_of") if as_of is not None else datetime.now(timezone.utc)
        age_days = (now - timestamp).total_seconds() / 86400
        if age_days < 0:
            return ScoreResult(
                score=None, status=ScoreStatus.FUTURE_TIMESTAMP, source_trust=trust,
                attribute=resolution.attribute, decay_mode=resolution.mode,
                half_life_days=resolution.half_life_days, age_days=age_days,
                timestamp_used=timestamp, timestamp_field=timestamp_field,
            )
        score = trust * 2 ** (-age_days / resolution.half_life_days)
        return ScoreResult(
            score=score, status=ScoreStatus.AVAILABLE, source_trust=trust,
            attribute=resolution.attribute, decay_mode=resolution.mode,
            half_life_days=resolution.half_life_days, age_days=age_days,
            timestamp_used=timestamp, timestamp_field=timestamp_field,
        )
