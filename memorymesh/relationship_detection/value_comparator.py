from memorymesh.relationship_detection.normalizer import FactNormalizer
from memorymesh.relationship_detection.schemas import CheckResult


class ValueComparator:
    """Compares exact canonical values and known single-valued DevOps fields."""

    SINGLE_VALUED_ATTRIBUTES = {
        "python_version", "node_version", "database", "memory", "cpu", "city",
    }

    def __init__(self, normalizer: FactNormalizer | None = None):
        self.normalizer = normalizer or FactNormalizer()

    def compare(self, attribute: str | None, incoming: str | None, existing: str | None) -> CheckResult:
        left, right = self.normalizer.value(incoming), self.normalizer.value(existing)
        if left is None or right is None:
            return CheckResult.UNKNOWN
        if left == right:
            return CheckResult.EQUAL
        normalized_attribute = self.normalizer.attribute(attribute)
        if normalized_attribute in self.SINGLE_VALUED_ATTRIBUTES:
            return CheckResult.INCOMPATIBLE
        return CheckResult.UNKNOWN
