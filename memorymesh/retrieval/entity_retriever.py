from memorymesh.database.connection import PostgresConnection
from memorymesh.database.queries import ACTIVE_ENTITY_QUERY
from memorymesh.retrieval.schemas import MemoryRecord, SearchHit


class EntityRetriever:
    def __init__(self, database: PostgresConnection):
        self.database = database

    def search(self, incoming, limit: int = 100, reference_time=None) -> list[SearchHit]:
        reference_time = reference_time or incoming.reference_time
        rows = self.database.fetch_all(
            ACTIVE_ENTITY_QUERY,
            (incoming.subject, reference_time, reference_time, limit),
        )
        return [SearchHit(memory=MemoryRecord.model_validate(row)) for row in rows]
