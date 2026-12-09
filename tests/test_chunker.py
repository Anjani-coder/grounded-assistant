"""Requirement 2: text is divided into chunks (size, overlap, metadata)."""

import pytest

from src.chunker import chunk_pages, split_text
from src.document_loader import PageText

LONG_TEXT = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(60))


def test_long_text_is_split_into_several_chunks():
    pieces = split_text(LONG_TEXT, chunk_size=200, overlap=40)
    assert len(pieces) > 3


def test_chunks_respect_the_size_limit():
    pieces = split_text(LONG_TEXT, chunk_size=200, overlap=40)
    assert all(len(piece) <= 200 for piece in pieces)


def test_neighbouring_chunks_overlap():
    pieces = split_text(LONG_TEXT, chunk_size=200, overlap=60)
    # The end of one chunk should reappear at the start of the next.
    tail_words = pieces[0].split()[-3:]
    assert all(word in pieces[1] for word in tail_words)


def test_no_text_is_lost():
    pieces = split_text(LONG_TEXT, chunk_size=200, overlap=40)
    original_words = set(LONG_TEXT.split())
    chunk_words = {word for piece in pieces for word in piece.split()}
    assert original_words == chunk_words


def test_short_text_is_one_chunk():
    assert split_text("Just one short sentence.", 200, 40) == ["Just one short sentence."]


def test_empty_text_gives_no_chunks():
    assert split_text("   ", 200, 40) == []


@pytest.mark.parametrize("size,overlap", [(100, 100), (100, 150), (100, -1), (0, 0)])
def test_invalid_settings_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        split_text("some text", size, overlap)


def test_large_overlap_still_finishes():
    pieces = split_text(LONG_TEXT, chunk_size=100, overlap=90)
    assert len(pieces) > 1


def test_metadata_is_preserved():
    pages = [
        PageText(source="report.pdf", page=1, text=LONG_TEXT),
        PageText(source="report.pdf", page=2, text="A short second page."),
    ]
    chunks = chunk_pages(pages, chunk_size=200, overlap=40)
    assert {c.source for c in chunks} == {"report.pdf"}
    assert {c.page for c in chunks} == {1, 2}
    page_two = [c for c in chunks if c.page == 2]
    assert page_two[0].text == "A short second page."


def test_chunk_ids_are_unique():
    pages = [PageText(source="a.txt", page=None, text=LONG_TEXT)]
    chunks = chunk_pages(pages, 200, 40)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
