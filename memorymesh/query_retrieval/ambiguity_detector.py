from collections import defaultdict


class AmbiguityDetector:
    """Find conflicting values across context scopes left unspecified by a query."""

    def detect(self, query, candidates) -> str | None:
        # A history request asks for the timeline, so distinct valid-time values
        # are evidence to report rather than an unresolved current-state choice.
        if getattr(query.intent, "value", query.intent) == "HISTORY":
            return None
        specified_context = {key.casefold() for key in (query.context or {})}
        grouped = defaultdict(list)
        for candidate in candidates:
            memory = candidate.memory
            grouped[(memory.subject.casefold(), memory.attribute.casefold())].append(memory)

        for (_, attribute), memories in grouped.items():
            values = {memory.value.strip().casefold() for memory in memories}
            contexts = {
                tuple(sorted(
                    (key.casefold(), value.strip().casefold())
                    for key, value in memory.context.items()
                    if key.casefold() not in specified_context
                ))
                for memory in memories
            }
            if len(values) <= 1:
                continue
            context_fields = sorted({
                key for memory in memories
                for key in memory.context
                if key.casefold() not in specified_context
            })
            labels = sorted({
                f"{key}={value}"
                for memory in memories
                for key, value in memory.context.items()
                if key in context_fields
            })
            if context_fields:
                return (
                    f"I found different {attribute} values across "
                    f"{', '.join(context_fields)} contexts ({', '.join(labels)}). "
                    f"Which context did you mean?"
                )
            return f"I found different {attribute} values for the same context and time. Which record should I use?"
        return None
