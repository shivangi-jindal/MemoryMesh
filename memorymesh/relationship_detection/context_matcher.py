from memorymesh.relationship_detection.schemas import CheckResult


class ContextMatcher:
    """Distinguishes same, explicitly different, and insufficiently known scope."""

    def compare(self, incoming: dict | None, existing: dict | None) -> CheckResult:
        left = {str(k).casefold(): str(v).strip().casefold() for k, v in (incoming or {}).items() if v is not None and str(v).strip()}
        right = {str(k).casefold(): str(v).strip().casefold() for k, v in (existing or {}).items() if v is not None and str(v).strip()}
        if not left and not right:
            # Both facts explicitly carry the same empty context object. Treat
            # the contexts as equal while still preserving `{}` as unknown
            # information in the fact itself.
            return CheckResult.MATCH
        shared = set(left) & set(right)
        if any(left[key] != right[key] for key in shared):
            return CheckResult.DIFFERENT
        if left and right and left == right:
            return CheckResult.MATCH
        return CheckResult.UNKNOWN
