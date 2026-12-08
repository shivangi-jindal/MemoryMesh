import re


class Normalizer:
    """Canonicalizes known values without changing the supporting sentence."""

    VALUES = {"postgres": "PostgreSQL", "postgresql": "PostgreSQL", "prod": "production", "stage": "staging", "dev": "development"}

    def normalize(self, value: str) -> str:
        cleaned = re.sub(r"\s+", " ", value).strip()
        return self.VALUES.get(cleaned.casefold(), cleaned)
