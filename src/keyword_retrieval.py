
import re

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Normalize text into searchable tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


class KeywordRetriever:
    """BM25-based keyword retrieval for incident knowledge."""

    def __init__(self, documents: list[dict]):
        self.documents = documents

        self.tokenized_corpus = [
            tokenize(document["text"])
            for document in documents
        ]

        self.index = (
            BM25Okapi(self.tokenized_corpus)
            if any(self.tokenized_corpus)
            else None
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict]:
        """Return documents ranked by BM25 relevance."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if self.index is None:
            return []

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices:
            score = float(scores[index])

            if score <= 0:
                continue

            document = self.documents[index]

            results.append({
                "id": document["id"],
                "text": document["text"],
                "metadata": document.get("metadata", {}),
                "keyword_score": score,
            })

            if len(results) >= top_k:
                break

        return results
