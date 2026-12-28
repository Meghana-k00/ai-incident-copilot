
from src.retrieval import IncidentRetriever
from src.keyword_retrieval import KeywordRetriever
from src.rank_fusion import reciprocal_rank_fusion


class HybridRetriever:
    """Combine semantic and keyword retrieval using RRF."""

    def __init__(self, retriever: IncidentRetriever):
        self.retriever = retriever

    def _load_indexed_documents(self) -> list[dict]:
        """Load knowledge documents from ChromaDB."""

        records = self.retriever.collection.get(
            include=["documents", "metadatas"]
        )

        return [
            {
                "id": document_id,
                "text": text,
                "metadata": metadata or {},
            }
            for document_id, text, metadata in zip(
                records["ids"],
                records["documents"],
                records["metadatas"],
            )
        ]

    def search(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int = 6,
        max_distance: float = 0.43,
    ) -> list[dict]:
        """Retrieve and combine semantic and keyword candidates."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if type(candidate_k) is not int or candidate_k < top_k:
            raise ValueError(
                "candidate_k must be an integer >= top_k"
            )

        documents = self._load_indexed_documents()

        if not documents:
            return []

        semantic_results = self.retriever.search(
            query,
            top_k=candidate_k,
            max_distance=max_distance,
        )

        if not semantic_results:
            return []

        keyword_retriever = KeywordRetriever(documents)

        keyword_results = keyword_retriever.search(
            query,
            top_k=candidate_k,
        )

        semantic_ids = {
            document["id"]
            for document in semantic_results
        }

        keyword_results = [
            document
            for document in keyword_results
            if document["id"] in semantic_ids
        ]

        return reciprocal_rank_fusion(
            [semantic_results, keyword_results],
            top_k=top_k,
        )
