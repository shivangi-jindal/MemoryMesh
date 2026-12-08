from memorymesh.database.connection import PostgresConnection
from memorymesh.database.queries import active_semantic_query
from memorymesh.retrieval.schemas import MemoryRecord, SearchHit


class SemanticRetriever:
    def __init__(self, database: PostgresConnection):
        self.database = database

    def search(self, incoming, limit: int = 100, reference_time=None) -> list[SearchHit]:
        reference_time = reference_time or incoming.reference_time
        if not incoming.embedding:
            return []
        actual_dimension = self.database.get_embedding_dimension()
        if len(incoming.embedding) != actual_dimension:
            raise ValueError(
                f"Incoming embedding has {len(incoming.embedding)} values; database expects {actual_dimension}"
            )
        rows = self.database.fetch_all(
            active_semantic_query(limit),
            (incoming.embedding, reference_time, reference_time, limit),
        )
        hits = []
        for row in rows:
            distance = float(row.pop("cosine_distance"))
            hits.append(SearchHit(memory=MemoryRecord.model_validate(row), cosine_distance=distance))
        return hits
