from memorymesh.retrieval.attribute_retriever import AttributeRetriever
from memorymesh.retrieval.candidate_merger import CandidateMerger
from memorymesh.retrieval.candidate_ranker import CandidateRanker, RankingWeights
from memorymesh.retrieval.entity_retriever import EntityRetriever
from memorymesh.retrieval.schemas import IncomingFact, RetrievalResult
from memorymesh.retrieval.semantic_retriever import SemanticRetriever


class RetrievalPipeline:
    """Searches at the incoming fact's valid_from and recency-ranks candidates."""

    def __init__(self, database, ranker: CandidateRanker | None = None, search_limit: int = 100):
        if search_limit <= 0:
            raise ValueError("search_limit must be greater than zero")
        self.entity = EntityRetriever(database)
        self.attribute = AttributeRetriever(database)
        self.semantic = SemanticRetriever(database)
        self.merger = CandidateMerger()
        self.ranker = ranker or CandidateRanker(RankingWeights())
        self.search_limit = search_limit

    def retrieve(self, incoming, top_k: int = 10) -> RetrievalResult:
        """Return all ranked candidates.

        `top_k` remains accepted for caller compatibility, but is metadata only;
        ranking sets processing order and never truncates the candidate set.
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not isinstance(incoming, IncomingFact):
            if hasattr(incoming, "fact"):
                incoming = IncomingFact.from_extracted(incoming)
            else:
                incoming = IncomingFact.model_validate(incoming)
        # Resolve once so every retrieval path uses the same reference instant.
        reference_time = incoming.reference_time
        entity_hits = self.entity.search(incoming, self.search_limit, reference_time)
        attribute_hits = self.attribute.search(incoming, self.search_limit, reference_time)
        semantic_hits = self.semantic.search(incoming, self.search_limit, reference_time)
        merged = self.merger.merge(entity_hits, attribute_hits, semantic_hits)
        ranked = self.ranker.rank(incoming, merged)
        return RetrievalResult(candidates=ranked, top_k=top_k, total_unique_candidates=len(merged))
