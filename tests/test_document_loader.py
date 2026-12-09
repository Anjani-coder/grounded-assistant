"""Requirement 1: documents can be loaded (and bad ones are handled)."""

from pathlib import Path

import pytest

from src.document_loader import DocumentLoadError, find_documents, load_document

SAMPLE = Path(__file__).parent.parent / "documents" / "nimbus_handbook.txt"


def test_sample_txt_is_loaded():
    pages = load_document(SAMPLE)
    assert len(pages) == 1
    assert pages[0].source == "nimbus_handbook.txt"
    assert pages[0].page is None  # TXT files have no pages
    assert "annual leave" in pages[0].text.lower()


def test_empty_txt_is_rejected(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(DocumentLoadError):
        load_document(empty)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(DocumentLoadError):
        load_document(tmp_path / "nope.txt")


def test_unsupported_type_is_rejected(tmp_path):
    other = tmp_path / "notes.docx"
    other.write_text("hello", encoding="utf-8")
    with pytest.raises(DocumentLoadError):
        load_document(other)


def test_windows_encoded_txt_is_still_readable(tmp_path):
    path = tmp_path / "cafe.txt"
    path.write_bytes("caf\xe9 menu".encode("cp1252"))  # not valid UTF-8
    assert "menu" in load_document(path)[0].text


def test_find_documents_lists_supported_files_only(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    (tmp_path / "b.pdf").write_bytes(b"")
    (tmp_path / "c.png").write_bytes(b"")
    names = [p.name for p in find_documents(tmp_path)]
    assert names == ["a.txt", "b.pdf"]


def test_pdf_pages_are_loaded_with_page_numbers(tmp_path):
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "two_pages.pdf"
    document = fitz.open()
    document.new_page().insert_text((72, 72), "First page about apples.")
    document.new_page().insert_text((72, 72), "Second page about oranges.")
    document.save(str(pdf_path))
    document.close()

    pages = load_document(pdf_path)
    assert [p.page for p in pages] == [1, 2]
    assert "oranges" in pages[1].text


def test_pdf_without_text_is_rejected(tmp_path):
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "blank.pdf"
    document = fitz.open()
    document.new_page()
    document.save(str(pdf_path))
    document.close()
    with pytest.raises(DocumentLoadError):
        load_document(pdf_path)


def test_corrupt_pdf_is_rejected(tmp_path):
    pytest.importorskip("fitz")
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf")
    with pytest.raises(DocumentLoadError):
        load_document(bad)
