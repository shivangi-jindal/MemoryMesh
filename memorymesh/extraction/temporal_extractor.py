import re
from datetime import date, datetime, time, timezone

from dateparser.search import search_dates


class TemporalExtractor:
    """Extract explicit validity bounds relative to one episode timestamp."""

    _START_MARKERS = re.compile(
        r"\b(as of|since|starting|beginning(?: on)?|effective(?: on)?|from|on|at|in)\b",
        re.IGNORECASE,
    )
    _END_MARKERS = re.compile(
        r"\b(valid until|valid through|until|through|up to|ending(?: on)?|ended on|expires on)\b",
        re.IGNORECASE,
    )
    _DATE_CUE = re.compile(
        r"\b(?:\d{1,4}(?:[-/.]\d{1,2}){1,2}|\d{1,2}:\d{2}|"
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
        r"today|yesterday|tomorrow|last|next|this|week|month|year|day)\b",
        re.IGNORECASE,
    )
    _FUTURE_PLAN = re.compile(r"\b(?:will|plan(?:s|ned)? to|intend(?:s|ed)? to|going to)\b", re.IGNORECASE)

    @staticmethod
    def _as_utc(value: str | datetime | date | None) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, date):
            parsed = datetime.combine(value, time.min)
        else:
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                try:
                    parsed = datetime.combine(date.fromisoformat(value), time.min)
                except ValueError:
                    return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _settings(reference_timestamp: datetime | None) -> dict:
        settings = {
            "PREFER_DATES_FROM": "past",
            "RETURN_AS_TIMEZONE_AWARE": True,
            "TIMEZONE": "UTC",
            "TO_TIMEZONE": "UTC",
        }
        if reference_timestamp is not None:
            settings["RELATIVE_BASE"] = reference_timestamp
        return settings

    def _dated_phrases(self, text: str, reference_timestamp: datetime | None):
        matches = search_dates(
            text,
            settings=self._settings(reference_timestamp),
            languages=["en"],
        ) or []
        cursor = 0
        for phrase, parsed in matches:
            position = text.lower().find(phrase.lower(), cursor)
            if position < 0:
                position = text.lower().find(phrase.lower())
            if position < 0:
                continue
            cursor = position + len(phrase)
            if not self._DATE_CUE.search(phrase):
                continue
            parsed_utc = self._as_utc(parsed)
            if parsed_utc is not None:
                yield position, parsed_utc

    @staticmethod
    def _nearest_marker(text: str, position: int, markers: re.Pattern) -> tuple[str, int] | None:
        preceding = [match for match in markers.finditer(text) if match.start() <= position]
        if not preceding:
            return None
        match = preceding[-1]
        return match.group(0).lower(), match.start()

    def extract_valid_from(
        self,
        text: str,
        reference_timestamp: str | datetime | date | None,
        *,
        fallback_to_reference: bool = True,
    ) -> str | None:
        future_plan = self._FUTURE_PLAN.search(text)
        reference = self._as_utc(reference_timestamp)
        candidates = list(self._dated_phrases(text, reference))
        if future_plan:
            # Keep an explicitly dated plan's intended effective time. An
            # undated plan remains unknown rather than becoming active now.
            planned_candidates = [
                (position, parsed)
                for position, parsed in candidates
                if position >= future_plan.end()
            ]
            for position, parsed in planned_candidates:
                end_marker = self._nearest_marker(text, position, self._END_MARKERS)
                start_marker = self._nearest_marker(text, position, self._START_MARKERS)
                if end_marker and (not start_marker or end_marker[1] > start_marker[1]):
                    continue
                return parsed.isoformat()
            return None
        historical_end_only_date_found = False
        for position, parsed in candidates:
            end_marker = self._nearest_marker(text, position, self._END_MARKERS)
            start_marker = self._nearest_marker(text, position, self._START_MARKERS)
            if end_marker and (not start_marker or end_marker[1] > start_marker[1]):
                if reference is None or parsed <= reference:
                    historical_end_only_date_found = True
                continue
            if start_marker or (len(candidates) == 1 and not end_marker):
                return parsed.isoformat()
        if historical_end_only_date_found:
            # An explicit end date does not establish when the fact began.
            # Keep that boundary without turning a historical interval into
            # one that starts when MemoryMesh received the statement.
            return None
        if fallback_to_reference and reference is not None:
            return reference.isoformat()
        return None

    def extract_valid_until(
        self,
        text: str,
        reference_timestamp: str | datetime | date | None,
    ) -> str | None:
        reference = self._as_utc(reference_timestamp)
        for position, parsed in self._dated_phrases(text, reference):
            end_marker = self._nearest_marker(text, position, self._END_MARKERS)
            start_marker = self._nearest_marker(text, position, self._START_MARKERS)
            if end_marker and (not start_marker or end_marker[1] > start_marker[1]):
                return parsed.isoformat()
        return None
