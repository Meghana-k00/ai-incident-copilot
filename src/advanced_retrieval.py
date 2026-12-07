
from src.retrieval import IncidentRetriever
from src.hybrid_retrieval import HybridRetriever
from src.reranking import rerank_documents
from src.relevance_filter import filter_relevant_documents


class AdvancedRetriever:
    """Unified advanced RAG retrieval pipeline."""

    def __init__(
        self,
        retriever: IncidentRetriever | None = None,
    ):
        self.retriever = (
            retriever
            if retriever is not None
            else IncidentRetriever()
        )

        self.hybrid_retriever = HybridRetriever(
            self.retriever
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int = 6,
        max_distance: float = 0.43,
        min_score_ratio: float = 0.80,
    ) -> list[dict]:
        """Retrieve, rerank and filter incident knowledge."""

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if type(candidate_k) is not int or candidate_k < top_k:
            raise ValueError(
                "candidate_k must be an integer >= top_k"
            )

        candidates = self.hybrid_retriever.search(
            query=query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            max_distance=max_distance,
        )

        reranked = rerank_documents(
            candidates,
            top_k=candidate_k,
        )

        return filter_relevant_documents(
            reranked,
            min_score_ratio=min_score_ratio,
            top_k=top_k,
        )
