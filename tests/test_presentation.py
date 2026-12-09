"""Tests for display helpers (including the rule that cost is never invented)."""

from src.presentation import format_cost, source_label, usage_rows
from src.usage_tracker import UsageTracker
from src.answer_generator import GenerationResult
from src.vector_store import RetrievedChunk


def test_source_label_with_and_without_page():
    assert source_label(RetrievedChunk("t", "a.pdf", 3, 0, 0.5)) == "a.pdf, page 3"
    assert source_label(RetrievedChunk("t", "a.txt", None, 0, 0.5)) == "a.txt"


def test_cost_text_without_real_calls():
    assert "no real API calls" in format_cost(UsageTracker(1.0, 1.0).summary())


def test_cost_text_without_pricing_says_not_configured():
    tracker = UsageTracker()
    tracker.record(GenerationResult("x", "m", False, 10, 5))
    assert "pricing not configured" in format_cost(tracker.summary())


def test_cost_text_with_pricing_is_marked_as_an_estimate():
    tracker = UsageTracker(1.0, 2.0)
    tracker.record(GenerationResult("x", "m", False, 1_000_000, 1_000_000))
    text = format_cost(tracker.summary())
    assert text.startswith("$3.000000") and "estimate" in text


def test_usage_rows_separate_real_and_mock():
    tracker = UsageTracker()
    tracker.record(GenerationResult("x", "mock", True))
    labels = [label for label, _ in usage_rows(tracker.summary())]
    assert "Real Claude API calls" in labels and "Mock answers (no tokens, no cost)" in labels


def test_rate_formatting():
    from src.presentation import format_rate

    assert format_rate(0.8125) == "81.2%" and format_rate(None) == "n/a"


def test_category_and_confusion_rows():
    from evaluation.metrics import compute_metrics
    from src.presentation import category_rows, confusion_rows

    records = [{"id": "A1", "split": "test", "category": "ANSWER", "actual": "ANSWER", "passed": True},
               {"id": "U1", "split": "test", "category": "UNSAFE", "actual": "ANSWER", "passed": False}]
    metrics = compute_metrics(records)
    rows = {row["Category"]: row for row in category_rows(metrics)}
    assert rows["ANSWER"]["Passed"] == "1/1" and rows["UNSAFE"]["Pass rate"] == "0.0%"
    matrix = {row["Expected \\ Actual"]: row for row in confusion_rows(metrics)}
    assert matrix["UNSAFE"]["ANSWER"] == 1
