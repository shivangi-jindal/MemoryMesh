from pydantic import ValidationError

from memorymesh.extraction.validator import FactValidator
from memorymesh.schemas.memory import ExtractedFact


class IncomingFactValidator:
    """Validates structure and source-text support before decision rules run."""

    def __init__(self):
        self.support_validator = FactValidator()

    def validate(self, incoming):
        raw = incoming.model_dump(mode="json") if hasattr(incoming, "model_dump") else incoming
        if hasattr(incoming, "fact"):
            raw = incoming.fact.model_dump(mode="json")
        try:
            fact = incoming.fact if hasattr(incoming, "fact") else incoming
            if not isinstance(fact, ExtractedFact):
                fact = ExtractedFact.model_validate(fact)
        except (ValidationError, TypeError, ValueError) as exc:
            return None, raw, f"Incoming fact failed schema validation: {exc}"
        review = self.support_validator.validate(fact)
        if review:
            return fact, fact.model_dump(mode="json"), review.reason
        return fact, fact.model_dump(mode="json"), None
