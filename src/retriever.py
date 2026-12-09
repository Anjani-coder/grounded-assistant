"""Retrieval: find the passages most similar to a question."""

from src.vector_store import RetrievedChunk


class Retriever:
    def __init__(self, embedder, store, top_k: int = 3, min_similarity: float = 0.30):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.min_similarity = min_similarity

    def search_all(self, question: str) -> list[RetrievedChunk]:
        """Top-k most similar chunks, best first, with NO relevance filtering.

        The scope check needs the raw best score even when it is low.
        """
        question_vector = self.embedder.embed([question])[0]
        return self.store.search(question_vector, self.top_k)

    def keep_relevant(self, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Drop passages whose similarity is below the relevance threshold."""
        return [chunk for chunk in candidates if chunk.similarity >= self.min_similarity]

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        """Search, then keep only relevant passages."""
        return self.keep_relevant(self.search_all(question))
