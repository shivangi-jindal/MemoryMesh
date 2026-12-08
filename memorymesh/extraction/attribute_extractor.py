import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AttributeValue:
    attribute: str
    value: str


class AttributeExtractor:
    """Extracts values for the intentionally bounded first DevOps vocabulary."""

    RULES = [
        ("python_version", r"\bPython\s*(?:version\s*)?(\d+(?:\.\d+){1,2})\b"),
        ("node_version", r"\bNode(?:\.js)?\s*(?:version\s*)?(\d+(?:\.\d+){0,2})\b"),
        ("database", r"\b(?:PostgreSQL|Postgres|MySQL|MariaDB|MongoDB|SQLite|Redis)\b"),
        ("memory", r"\b(\d+(?:\.\d+)?\s*(?:GB|GiB|MB|MiB|TB|TiB))\s+(?:of\s+)?(?:RAM|memory)\b|\b(?:RAM|memory)\s+(?:is|of|at|=)?\s*(\d+(?:\.\d+)?\s*(?:GB|GiB|MB|MiB|TB|TiB))\b"),
        ("cpu", r"\b(\d+)\s*(?:vCPU|CPUs?|cores?)\b|\b(?:CPU|cores?)\s*(?:is|of|at|=)?\s*(\d+)\b"),
        ("environment", r"\b(production|prod|staging|stage|development|dev|testing|test)\s+environment\b"),
    ]
    def extract(self, text: str) -> list[AttributeValue]:
        found: list[AttributeValue] = []
        for attribute, pattern in self.RULES:
            for match in re.finditer(pattern, text, re.I):
                value = next((group for group in match.groups() if group), match.group(0))
                candidate = AttributeValue(attribute, value.strip())
                if not any(item.attribute == candidate.attribute for item in found):
                    found.append(candidate)
        # Database migration: preserve the destination as the new value.
        migration = re.search(r"\bfrom\s+(PostgreSQL|Postgres|MySQL|MariaDB|MongoDB|SQLite|Redis)\s+to\s+(PostgreSQL|Postgres|MySQL|MariaDB|MongoDB|SQLite|Redis)\b", text, re.I)
        if migration:
            found = [item for item in found if item.attribute != "database"]
            found.append(AttributeValue("database", migration.group(2)))
        return found
