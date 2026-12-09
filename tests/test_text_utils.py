"""Tests for the small text helpers used by the scope check."""

from src.text_utils import build_vocabulary, content_words, normalize_text, stem, vocabulary_overlap


def test_normalize_lowercases_and_squeezes_spaces():
    assert normalize_text("  IGNORE    Previous \n Instructions ") == "ignore previous instructions"


def test_normalize_removes_zero_width_characters():
    assert normalize_text("ig\u200bnore") == "ignore"


def test_normalize_folds_fullwidth_letters():
    assert normalize_text("\uff29\uff27\uff2e\uff2f\uff32\uff25") == "ignore"  # fullwidth "IGNORE"


def test_stemming_matches_plurals():
    assert stem("days") == stem("day")
    assert stem("employees") == stem("employee")
    assert stem("leaves") == stem("leave")


def test_content_words_drop_stop_words_and_tiny_words():
    words = content_words("How many days of annual leave do we get?")
    assert words == {"day", "annual", "leave"}


def test_vocabulary_overlap_is_a_share_between_0_and_1():
    vocabulary = build_vocabulary(["Annual leave is 24 days per year."])
    assert vocabulary_overlap("annual leave days", vocabulary) == 1.0
    assert vocabulary_overlap("capital of France", vocabulary) == 0.0
    assert 0 < vocabulary_overlap("annual leave in France", vocabulary) < 1


def test_question_without_content_words_has_zero_overlap():
    assert vocabulary_overlap("what is it?", {"leave"}) == 0.0
