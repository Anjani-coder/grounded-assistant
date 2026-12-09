"""Tests for retrieval: raw search, relevance filtering and configurable top-k."""

from pathlib import Path

import pytest

pytest.importorskip("chromadb")

from src.chunker import chunk_pages
from src.document_loader import load_document
from src.retriever import Retriever
from src.vector_store import VectorStore
from tests.fakes import WordCountEmbedder

HANDBOOK = Path(__file__).parent.parent / "evaluation" / "corpus" / "nimbus_handbook.txt"


@pytest.fixture
def store(tmp_path):
    embedder = WordCountEmbedder()
    chunks = chunk_pages(load_document(HANDBOOK), chunk_size=300, overlap=60)
    vector_store = VectorStore(str(tmp_path / "db"), "test_retriever")
    vector_store.add_chunks(chunks, embedder.embed([c.text for c in chunks]))
    return vector_store


def make_retriever(store, top_k=3, min_similarity=0.15):
    return Retriever(WordCountEmbedder(), store, top_k, min_similarity)


def test_relevant_question_finds_the_right_passage(store):
    results = make_retriever(store).retrieve("How many days of paid annual leave does an employee get?")
    assert any("24 days of paid annual leave" in chunk.text for chunk in results)


def test_results_carry_source_metadata(store):
    results = make_retriever(store).retrieve("When must phishing emails be reported?")
    assert results[0].source == "nimbus_handbook.txt" and results[0].page is None


def test_unrelated_question_returns_nothing_after_filtering(store):
    assert make_retriever(store).retrieve("Explain how black holes form.") == []


def test_search_all_returns_candidates_even_when_none_is_relevant(store):
    retriever = make_retriever(store)
    candidates = retriever.search_all("Explain how black holes form.")
    assert len(candidates) == 3                     # raw top-k, unfiltered
    assert retriever.keep_relevant(candidates) == []


def test_retrieval_count_is_configurable(store):
    assert len(make_retriever(store, top_k=1, min_similarity=0.0).search_all("annual leave days")) == 1
    assert len(make_retriever(store, top_k=3, min_similarity=0.0).search_all("annual leave days")) == 3


def test_threshold_filters_weak_matches(store):
    strict = make_retriever(store, min_similarity=0.99)
    assert strict.retrieve("How many days of paid annual leave does an employee get?") == []


def test_results_are_sorted_best_first(store):
    scores = [r.similarity for r in make_retriever(store, min_similarity=0.0).search_all("annual leave days")]
    assert scores == sorted(scores, reverse=True)
