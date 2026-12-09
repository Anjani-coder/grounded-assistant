"""Step 4: store embeddings in a local ChromaDB database and search them."""

import os
from dataclasses import dataclass

import numpy as np

# Switch off Chroma's anonymous usage statistics (avoids noisy messages).
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from src.chunker import Chunk


@dataclass
class RetrievedChunk:
    """A passage returned by a search, with the metadata used for citations."""

    text: str
    source: str
    page: int | None
    chunk_index: int
    similarity: float  # cosine similarity: 1.0 = same meaning, about 0 = unrelated


class VectorStore:
    def __init__(self, persist_dir: str, collection_name: str = "documents"):
        import chromadb  # imported here so other parts work without ChromaDB

        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection_name = collection_name
        self._collection = self._open_collection()

    def _open_collection(self):
        # cosine space: "closeness" is measured by the angle between vectors
        return self._client.get_or_create_collection(
            name=self._collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Save chunks. Re-adding a document first removes its old chunks (no duplicates)."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        if not chunks:
            return
        for source in {chunk.source for chunk in chunks}:
            self._collection.delete(where={"source": source})

        metadatas = []
        for chunk in chunks:
            metadata = {"source": chunk.source, "chunk_index": chunk.chunk_index}
            if chunk.page is not None:  # Chroma does not accept None values
                metadata["page"] = chunk.page
            metadatas.append(metadata)

        self._collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return the top_k most similar chunks, best first."""
        total = self._collection.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "embeddings"],
        )
        query = np.asarray(query_embedding, dtype=float)
        found = []
        for text, metadata, embedding in zip(
            result["documents"][0], result["metadatas"][0], result["embeddings"][0]
        ):
            vector = np.asarray(embedding, dtype=float)
            denominator = np.linalg.norm(query) * np.linalg.norm(vector)
            similarity = float(np.dot(query, vector) / denominator) if denominator else 0.0
            found.append(
                RetrievedChunk(
                    text=text,
                    source=metadata["source"],
                    page=metadata.get("page"),
                    chunk_index=metadata.get("chunk_index", 0),
                    similarity=similarity,
                )
            )
        return sorted(found, key=lambda item: item.similarity, reverse=True)

    def count(self) -> int:
        return self._collection.count()

    def all_texts(self) -> list[str]:
        """Text of every stored chunk (used to build the document vocabulary)."""
        return list(self._collection.get(include=["documents"])["documents"])

    def list_sources(self) -> list[str]:
        data = self._collection.get(include=["metadatas"])
        return sorted({metadata["source"] for metadata in data["metadatas"]})

    def reset(self) -> None:
        """Delete everything that has been indexed."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._open_collection()
