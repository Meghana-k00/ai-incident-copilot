
import math


def filter_relevant_documents(
    documents: list[dict],
    min_score_ratio: float = 0.80,
    top_k: int = 3,
) -> list[dict]:
    """Filter reranked documents using a relative score threshold."""

    if (
        isinstance(min_score_ratio, bool)
        or not isinstance(min_score_ratio, (int, float))
        or not math.isfinite(min_score_ratio)
        or not 0 < min_score_ratio <= 1
    ):
        raise ValueError(
            "min_score_ratio must be between 0 and 1"
        )

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    if not documents:
        return []

    ranked_documents = sorted(
        documents,
        key=lambda document: (
            -document["rerank_score"],
            document["id"],
        ),
    )

    best_score = ranked_documents[0]["rerank_score"]

    if best_score <= 0:
        return []

    filtered_documents = []

    for document in ranked_documents:
        score_ratio = (
            document["rerank_score"] / best_score
        )

        if score_ratio >= min_score_ratio:
            filtered_documents.append({
                **document,
                "relevance_ratio": score_ratio,
            })

        if len(filtered_documents) >= top_k:
            break

    return filtered_documents
