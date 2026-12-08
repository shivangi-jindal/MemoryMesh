from memorymesh.relationship_detection.normalizer import FactNormalizer
from memorymesh.relationship_detection.schemas import CheckResult


class EntityMatcher:
    def __init__(self, normalizer: FactNormalizer | None = None):
        self.normalizer = normalizer or FactNormalizer()

    def compare(self, incoming: str | None, existing: str | None) -> CheckResult:
        left, right = self.normalizer.entity(incoming), self.normalizer.entity(existing)
        if left is None or right is None:
            return CheckResult.UNKNOWN
        return CheckResult.MATCH if left == right else CheckResult.DIFFERENT
