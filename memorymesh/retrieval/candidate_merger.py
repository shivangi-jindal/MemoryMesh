from memorymesh.retrieval.schemas import SearchHit


class CandidateMerger:
    """Combines search result lists and keeps their provenance per memory."""

    def merge(self, entity_hits: list[SearchHit], attribute_hits: list[SearchHit], semantic_hits: list[SearchHit]):
        merged: dict[str, dict] = {}
        for source, hits in (("entity", entity_hits), ("attribute", attribute_hits), ("semantic", semantic_hits)):
            for hit in hits:
                item = merged.setdefault(hit.memory.memory_id, {"memory": hit.memory, "matched_by": set(), "cosine_distance": None})
                item["matched_by"].add(source)
                if source == "semantic" and hit.cosine_distance is not None:
                    old = item["cosine_distance"]
                    if old is None or hit.cosine_distance < old:
                        item["cosine_distance"] = hit.cosine_distance
        return [
            {
                "memory": item["memory"],
                "matched_by": sorted(item["matched_by"]),
                "cosine_distance": item["cosine_distance"],
            }
            for item in merged.values()
        ]
