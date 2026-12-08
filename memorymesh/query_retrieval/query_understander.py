from datetime import datetime
from typing import Protocol

from memorymesh.query_retrieval.schemas import LLMQueryUnderstanding, RetrievalQuery


class QueryUnderstander(Protocol):
    def understand(self, question: str, reference_timestamp: datetime) -> LLMQueryUnderstanding:
        """Return structured query criteria without inventing unknown values."""
        ...


class QueryUnderstandingError(ValueError):
    """Query extraction could not be validated against the user's question."""


def validate_understanding(
    raw: LLMQueryUnderstanding,
    question: str,
    reference_timestamp: datetime,
    *,
    supported_attributes: set[str],
    context_keys: set[str],
    date_reference: datetime | None,
) -> RetrievalQuery:
    """Validate provider criteria against explicit question evidence."""
    result = LLMQueryUnderstanding.model_validate(raw)
    normalized = " ".join(question.split()).casefold()

    if result.entity is not None:
        entity = " ".join(result.entity.split())
        if not entity or entity.casefold() not in normalized:
            raise QueryUnderstandingError("The extracted entity is not present in the question")
    else:
        entity = None

    attribute = result.attribute
    if attribute is not None:
        if attribute not in supported_attributes:
            raise QueryUnderstandingError(f"Unsupported query attribute: {attribute}")
        if not any(cue in normalized for cue in _attribute_cues(attribute)):
            raise QueryUnderstandingError("The extracted attribute is not supported by the question")

    context = result.context
    if context is not None:
        if set(context) - context_keys:
            raise QueryUnderstandingError("The extracted context contains unsupported keys")
        for key, value in context.items():
            if not value.strip() or value.casefold() not in normalized:
                raise QueryUnderstandingError(f"The extracted {key} context is not explicit in the question")
        context = dict(context) or None

    if result.intent.value == "HISTORICAL":
        if result.reference_time is None or date_reference is None:
            raise QueryUnderstandingError("A historical query must identify an explicit reference date")
        parsed = _parse_timestamp(result.reference_time)
        if parsed.date() != date_reference.date():
            raise QueryUnderstandingError("The extracted historical date differs from the question")
        reference_time = parsed
    else:
        if result.reference_time is not None or date_reference is not None:
            raise QueryUnderstandingError("A dated question must be interpreted as historical")
        reference_time = reference_timestamp

    return RetrievalQuery(
        original_question=question,
        semantic_query=question,
        entity=entity,
        attribute=attribute,
        context=context,
        reference_time=reference_time,
        intent=result.intent,
    )


def _parse_timestamp(value: str) -> datetime:
    from datetime import date, time, timezone

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = datetime.combine(date.fromisoformat(value), time.min, tzinfo=timezone.utc)
        except ValueError as exc:
            raise QueryUnderstandingError("Historical reference_time must be an ISO date or timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise QueryUnderstandingError("Historical reference_time must include a timezone")
    return parsed.astimezone(timezone.utc)


def _attribute_cues(attribute: str) -> tuple[str, ...]:
    """Terms for the existing bounded extraction vocabulary, not new aliases."""
    return {
        "python_version": ("python",),
        "node_version": ("node",),
        "database": ("database", "db", "postgres", "mysql", "mariadb", "mongodb", "sqlite", "redis"),
        "memory": ("memory", "ram"),
        "cpu": ("cpu", "core", "vcpu"),
        "environment": ("environment", "production", "prod", "staging", "stage", "development", "dev", "testing", "test"),
    }.get(attribute, ())
