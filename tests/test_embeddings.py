"""Requirement 3: embeddings are generated.

The first tests use the fake embedder. The last test uses the REAL
all-MiniLM-L6-v2 model; it is skipped if the model cannot be loaded
(for example: packages not installed, or no internet for the first download).
"""

import math

import pytest

from tests.fakes import WordCountEmbedder


def test_fake_embedder_returns_one_vector_per_text():
    vectors = WordCountEmbedder().embed(["annual leave days", "password manager"])
    assert len(vectors) == 2
    assert len(vectors[0]) == WordCountEmbedder.dimension


def test_fake_vectors_are_normalised_and_repeatable():
    embedder = WordCountEmbedder()
    first = embedder.embed(["annual leave days"])[0]
    assert abs(math.sqrt(sum(v * v for v in first)) - 1.0) < 1e-9
    assert first == embedder.embed(["annual leave days"])[0]


def test_empty_input_gives_empty_output():
    from src.embeddings import Embedder

    assert Embedder().embed([]) == []  # does not load the model


def test_real_model_creates_384_dimensional_embeddings():
    pytest.importorskip("sentence_transformers")
    from src.embeddings import Embedder, EmbeddingError

    embedder = Embedder("all-MiniLM-L6-v2")
    try:
        vectors = embedder.embed(
            ["Employees get 24 days of annual leave.", "How many vacation days do staff receive?", "Bananas are yellow."]
        )
    except EmbeddingError as error:
        pytest.skip(f"Real model not available here: {error}")

    assert len(vectors) == 3 and len(vectors[0]) == 384

    def cosine(a, b):
        return sum(x * y for x, y in zip(a, b))

    # Similar meaning should score higher than unrelated meaning.
    assert cosine(vectors[0], vectors[1]) > cosine(vectors[0], vectors[2])
