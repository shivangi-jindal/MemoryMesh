from memorymesh.schemas.memory import ExtractedFact, ReviewItem


class FactValidator:
    """Checks evidence support and minimum completeness beyond schema typing."""

    def validate(self, fact: ExtractedFact) -> ReviewItem | None:
        original = fact.text.casefold()
        if fact.subject.casefold() not in original:
            return ReviewItem(text=fact.text, reason="Subject is not explicitly supported by the sentence.", source_id=fact.source_id)
        # Values may be normalized (e.g. Postgres -> PostgreSQL), so compare a
        # conservative alias form too. Numeric/resource values must be present.
        supported = fact.value.casefold() in original
        if fact.attribute == "database" and fact.value == "PostgreSQL":
            supported = supported or "postgres" in original
        if not supported:
            return ReviewItem(text=fact.text, reason="Extracted value is not supported by the sentence.", source_id=fact.source_id)
        if not fact.attribute or not fact.value:
            return ReviewItem(text=fact.text, reason="Attribute or value is missing.", source_id=fact.source_id)
        return None
