
def rerank_documents(
    documents: list[dict],
    top_k: int = 3,
) -> list[dict]:
    """Rerank hybrid retrieval candidates using weighted scores."""

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    if not documents:
        return []

    max_keyword_score = max(
        document.get("keyword_score", 0.0)
        for document in documents
    )

    max_rrf_score = max(
        document.get("rrf_score", 0.0)
        for document in documents
    )

    reranked_documents = []

    for document in documents:
        semantic_score = max(
            0.0,
            min(1.0, 1.0 - document["distance"]),
        )

        keyword_score = (
            document.get("keyword_score", 0.0)
            / max_keyword_score
            if max_keyword_score > 0
            else 0.0
        )

        rrf_score = (
            document.get("rrf_score", 0.0)
            / max_rrf_score
            if max_rrf_score > 0
            else 0.0
        )

        rerank_score = (
            0.70 * semantic_score
            + 0.15 * keyword_score
            + 0.15 * rrf_score
        )

        reranked_documents.append({
            **document,
            "semantic_score": semantic_score,
            "normalized_keyword_score": keyword_score,
            "normalized_rrf_score": rrf_score,
            "rerank_score": rerank_score,
        })

    return sorted(
        reranked_documents,
        key=lambda document: (
            -document["rerank_score"],
            document["id"],
        ),
    )[:top_k]
