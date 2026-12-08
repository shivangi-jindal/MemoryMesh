from datetime import date, datetime, time, timezone

from memorymesh.decision_engine.schemas import TimestampComparison


class TimestampComparator:
    """Compares incoming effective time with existing memory effective time."""

    @staticmethod
    def _parse(value, field: str) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            result = value
        elif isinstance(value, date):
            result = datetime.combine(value, time.min, tzinfo=timezone.utc)
        elif isinstance(value, str):
            try:
                result = datetime.fromisoformat(value)
            except ValueError:
                try:
                    result = datetime.combine(date.fromisoformat(value), time.min, tzinfo=timezone.utc)
                except ValueError as exc:
                    raise ValueError(f"Invalid {field} timestamp: {value!r}") from exc
        else:
            raise ValueError(f"Invalid {field} timestamp type: {type(value).__name__}")
        if result.tzinfo is None or result.utcoffset() is None:
            raise ValueError(f"{field} timestamp must be timezone-aware")
        return result.astimezone(timezone.utc)

    def compare(self, fact, source, memory) -> TimestampComparison:
        incoming_value = fact.valid_from
        incoming_field = "valid_from"
        if incoming_value is None:
            incoming_value = source.event_date
            incoming_field = "source_event_date"

        existing_value = memory.valid_from
        existing_field = "valid_from"
        if existing_value is None:
            existing_value = getattr(memory, "recorded_at", None)
            existing_field = "recorded_at"

        incoming = self._parse(incoming_value, "incoming")
        existing = self._parse(existing_value, "existing")
        newer = incoming > existing if incoming is not None and existing is not None else None
        return TimestampComparison(
            incoming_timestamp=incoming,
            existing_timestamp=existing,
            incoming_is_newer=newer,
            incoming_timestamp_field=incoming_field if incoming is not None else None,
            existing_timestamp_field=existing_field if existing is not None else None,
        )
