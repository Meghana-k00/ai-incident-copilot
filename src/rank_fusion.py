
def reciprocal_rank_fusion(
    ranked_results: list[list[dict]],
    k: int = 60,
    top_k: int = 3,
) -> list[dict]:
    """Combine multiple retrieval rankings using RRF."""

    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    fused_documents = {}

    for results in ranked_results:
        seen_ids = set()

        for rank, document in enumerate(results, start=1):
            document_id = document["id"]

            if document_id in seen_ids:
                continue

            seen_ids.add(document_id)

            if document_id not in fused_documents:
                fused_documents[document_id] = {
                    **document,
                    "rrf_score": 0.0,
                }
            else:
                for key, value in document.items():
                    if key != "rrf_score":
                        fused_documents[document_id][key] = value

            fused_documents[document_id]["rrf_score"] += (
                1.0 / (k + rank)
            )

    ranked_documents = sorted(
        fused_documents.values(),
        key=lambda document: (
            -document["rrf_score"],
            document["id"],
        ),
    )

    return ranked_documents[:top_k]
