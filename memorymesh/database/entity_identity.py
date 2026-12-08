import unicodedata


def canonical_entity_name(name: str) -> str:
    """Normalize display whitespace and Unicode without changing casing."""
    if not isinstance(name, str):
        raise TypeError("Entity names must be strings")
    canonical = " ".join(unicodedata.normalize("NFKC", name).split())
    if not canonical:
        raise ValueError("Entity names must not be blank")
    return canonical


def normalize_entity_name(name: str) -> str:
    """Return the exact-match entity key used by all MemoryMesh writes."""
    return canonical_entity_name(name).casefold()
