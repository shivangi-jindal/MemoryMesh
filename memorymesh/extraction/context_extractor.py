import re


class ContextExtractor:
    """Extracts only explicitly stated environment, project and region context."""

    PATTERNS = {
        "environment": r"\b(?:in|on|for)\s+(?:the\s+)?(production|prod|staging|stage|development|dev|testing|test)(?:\s+environment)?\b",
        "region": r"\b(?:in|region\s*[:=])\s*(ap-[a-z]+-\d|us-[a-z]+-\d|eu-[a-z]+-\d)\b",
        "project": r"\b(?:project|platform)\s+([\w -]+?)(?=\s+(?:in|on|using|runs|has|with|from|to)\b|[,.]|$)",
    }

    def extract(self, text: str) -> dict[str, str]:
        found: dict[str, str] = {}
        for key, pattern in self.PATTERNS.items():
            match = re.search(pattern, text, re.I)
            if match:
                found[key] = match.group(1).strip()
        return found
