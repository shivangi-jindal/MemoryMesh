from datetime import date, datetime, time, timezone

from memorymesh.relationship_detection.schemas import CheckResult


class TemporalChecker:
    """Checks closed/open validity intervals without guessing missing bounds."""

    @staticmethod
    def _parse(value) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, date):
            parsed = datetime.combine(value, time.min)
        elif isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError:
                try:
                    parsed = datetime.combine(date.fromisoformat(value), time.min)
                except ValueError as exc:
                    raise ValueError(f"Invalid validity date: {value!r}") from exc
        else:
            raise ValueError(f"Unsupported validity date type: {type(value).__name__}")
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def compare(self, incoming_from, incoming_until, existing_from, existing_until) -> CheckResult:
        new_start = self._parse(incoming_from)
        new_end = self._parse(incoming_until)
        old_start = self._parse(existing_from)
        old_end = self._parse(existing_until)
        if new_start and new_end and new_end < new_start:
            raise ValueError("Incoming valid_until is earlier than valid_from")
        if old_start and old_end and old_end < old_start:
            raise ValueError("Existing valid_until is earlier than valid_from")
        if new_start is None or old_start is None:
            return CheckResult.UNKNOWN
        # Intervals are half-open: [valid_from, valid_until). An end exactly
        # equal to the other interval's start is a sequential transition, not
        # an overlap. Null end means an open-ended interval.
        if (new_end is None or old_start < new_end) and (old_end is None or new_start < old_end):
            return CheckResult.OVERLAP
        return CheckResult.NON_OVERLAP
