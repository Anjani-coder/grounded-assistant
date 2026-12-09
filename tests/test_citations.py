"""Tests for strict citation validation."""

from src.citations import extract_citations, validate_citations
from src.vector_store import RetrievedChunk


def passage(text, source="doc.txt"):
    return RetrievedChunk(text=text, source=source, page=None, chunk_index=0, similarity=0.8)


PASSAGES = [
    passage("Employees receive 24 days of paid annual leave."),
    passage("Sick leave is 10 days per year. A doctor's note is needed after 3 days."),
]


def test_valid_answer_with_matching_number_passes():
    check = validate_citations("Employees get 24 days of leave [1].", PASSAGES)
    assert check.valid and check.cited == [1]


def test_answer_without_citation_is_invalid():
    assert not validate_citations("Employees get 24 days of leave.", PASSAGES).valid


def test_citation_to_a_passage_that_does_not_exist_is_invalid():
    check = validate_citations("Employees get 24 days [7].", PASSAGES)
    assert not check.valid
    assert "7" in check.problems[0]


def test_citation_zero_is_invalid():
    assert not validate_citations("Employees get 24 days [0].", PASSAGES).valid


def test_number_missing_from_the_cited_passage_is_invalid():
    check = validate_citations("Employees get 30 days of leave [1].", PASSAGES)
    assert not check.valid
    assert "30" in check.problems[0]


def test_number_must_be_in_the_CITED_passage_not_just_any_passage():
    # 10 appears in passage 2, but the answer cites passage 1
    assert not validate_citations("Sick leave is 10 days [1].", PASSAGES).valid
    assert validate_citations("Sick leave is 10 days [2].", PASSAGES).valid


def test_several_citations_are_all_checked():
    check = validate_citations("24 days of annual leave [1] and 10 days of sick leave [2].", PASSAGES)
    assert check.valid and check.cited == [1, 2]


def test_numbers_must_match_whole_tokens():
    # "4" appears inside "24" but is not the same number
    assert not validate_citations("Employees get 4 days [1].", PASSAGES).valid


def test_answer_without_numbers_only_needs_valid_markers():
    assert validate_citations("Annual leave is paid [1].", PASSAGES).valid


def test_extract_citations_is_sorted_and_unique():
    assert extract_citations("a [2] b [1] c [2]") == [1, 2]
