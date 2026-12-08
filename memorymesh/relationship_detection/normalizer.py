import re

from memorymesh.extraction.normalizer import Normalizer as ValueNormalizer


class FactNormalizer:
    """Apply only established lexical normalization before deterministic checks."""

    def __init__(self):
        self.values = ValueNormalizer()

    @staticmethod
    def entity(value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return re.sub(r"\s+", " ", value).strip().casefold()

    @staticmethod
    def attribute(value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return re.sub(r"\s+", "_", value).strip().casefold()

    def value(self, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return self.values.normalize(value).casefold()
