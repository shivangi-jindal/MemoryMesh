import re


class EntityExtractor:
    """Recognizes configured entity names and conservative DevOps noun phrases."""

    def __init__(self, known_entities: dict[str, list[str]] | None = None):
        self.aliases = {alias.casefold(): canonical for canonical, aliases in (known_entities or {}).items() for alias in [canonical, *aliases]}

    def extract(self, text: str) -> str | None:
        # Keep the legacy preference order for property extraction: configured
        # aliases first, followed by the existing generic pattern sequence.
        for alias, canonical in sorted(self.aliases.items(), key=lambda pair: len(pair[0]), reverse=True):
            if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text, re.I):
                return canonical
        patterns = (
            r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)+(?:-service|-api|-worker)?)\b",
            r"\b((?:server|host|cluster|instance|database|service|application|app|container)\s+[\w.-]+)\b",
        )
        for pattern in patterns:
            match = re.search(pattern, text, re.I)
            if match:
                return match.group(1).strip()
        return None

    def extract_mentions(self, text: str) -> list[tuple[str, int, int]]:
        """Return recognized entity mentions as (canonical text, start, end).

        The patterns and aliases are shared with the legacy single-entity
        method, so property extraction keeps its existing first-match behavior.
        """
        mentions: list[tuple[str, int, int]] = []
        for alias, canonical in sorted(self.aliases.items(), key=lambda pair: len(pair[0]), reverse=True):
            for match in re.finditer(rf"(?<!\w){re.escape(alias)}(?!\w)", text, re.I):
                mentions.append((canonical, match.start(), match.end()))
        patterns = (
            r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)+(?:-service|-api|-worker)?)\b",
            r"\b((?:server|host|cluster|instance|database|service|application|app|container)\s+[\w.-]+)\b",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.I):
                mentions.append((match.group(1).strip(), match.start(1), match.end(1)))
        # Prefer the longest recognized span at a given location and discard
        # nested aliases/patterns that refer to the same mention.
        mentions.sort(key=lambda item: (item[1], -(item[2] - item[1])))
        selected: list[tuple[str, int, int]] = []
        for mention in mentions:
            if selected and mention[1] < selected[-1][2]:
                continue
            selected.append(mention)
        return selected
