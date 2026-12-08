from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping


class DecayCategory(StrEnum):
    FAST = "fast"
    MODERATE = "moderate"
    STABLE = "stable"


class DecayMode(StrEnum):
    HALF_LIFE = "half_life"
    NO_DECAY = "no_decay"
    UNCONFIGURED = "unconfigured"


@dataclass(frozen=True)
class AttributeDecayRule:
    category: DecayCategory
    half_life_days: float | None

    def __post_init__(self):
        if self.category == DecayCategory.STABLE:
            if self.half_life_days is not None:
                raise ValueError("Stable attributes must have no half-life")
        elif self.half_life_days is None or self.half_life_days <= 0:
            raise ValueError("Decaying attributes require a positive half-life")

    @property
    def mode(self) -> DecayMode:
        return DecayMode.NO_DECAY if self.category == DecayCategory.STABLE else DecayMode.HALF_LIFE


DEFAULT_ATTRIBUTE_DECAY_RULES = MappingProxyType({
    "python_version": AttributeDecayRule(DecayCategory.FAST, 30),
    "ip_address": AttributeDecayRule(DecayCategory.FAST, 30),
    "database": AttributeDecayRule(DecayCategory.MODERATE, 180),
    "cloud_provider": AttributeDecayRule(DecayCategory.MODERATE, 180),
    "founding_date": AttributeDecayRule(DecayCategory.STABLE, None),
})


@dataclass(frozen=True)
class DecayResolution:
    attribute: str
    category: DecayCategory | None
    mode: DecayMode
    half_life_days: float | None


class AttributeDecayPolicy:
    """Central attribute-to-decay configuration; unknowns resolve explicitly."""

    def __init__(self, rules: Mapping[str, AttributeDecayRule] | None = None):
        configured = DEFAULT_ATTRIBUTE_DECAY_RULES if rules is None else rules
        self._rules = {self._normalize(name): rule for name, rule in configured.items()}
        if any(not name for name in self._rules):
            raise ValueError("Attribute names in decay policy must be non-empty")

    @staticmethod
    def _normalize(attribute: str) -> str:
        return "_".join(attribute.strip().casefold().split()) if isinstance(attribute, str) else ""

    @property
    def rules(self) -> Mapping[str, AttributeDecayRule]:
        return MappingProxyType(self._rules)

    def resolve(self, attribute: str) -> DecayResolution:
        normalized = self._normalize(attribute)
        rule = self._rules.get(normalized)
        if rule is None:
            return DecayResolution(normalized, None, DecayMode.UNCONFIGURED, None)
        return DecayResolution(normalized, rule.category, rule.mode, rule.half_life_days)
