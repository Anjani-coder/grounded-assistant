"""Step 3: turn text into embeddings (lists of numbers) with Sentence Transformers.

An embedding captures the MEANING of a text. Texts with similar meaning get
similar vectors, which lets us search by meaning instead of exact keywords.
The model runs locally and is free. The first run downloads it (about 90 MB).
"""


class EmbeddingError(Exception):
    """Raised when the embedding model cannot be loaded."""


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None  # loaded on first use, so importing this file is fast

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                raise EmbeddingError("sentence-transformers is not installed. Run: pip install -r requirements.txt")
            except Exception as error:  # e.g. no internet on first download
                raise EmbeddingError(
                    f"Could not load embedding model '{self.model_name}'. "
                    f"The first run needs internet to download it. Details: {error}"
                ) from error
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one normalised vector (length 384 for all-MiniLM-L6-v2) per text."""
        if not texts:
            return []
        model = self._load_model()
        # normalize_embeddings=True makes every vector length 1, so
        # cosine similarity is simply the dot product of two vectors.
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()
