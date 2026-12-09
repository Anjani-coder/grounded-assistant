"""Tests for token and cost tracking."""

from src.answer_generator import GenerationResult
from src.usage_tracker import UsageTracker


def real(input_tokens, output_tokens):
    return GenerationResult(text="x", model="some-model", is_mock=False,
                            input_tokens=input_tokens, output_tokens=output_tokens)


def mock():
    return GenerationResult(text="x", model="mock", is_mock=True)


def test_real_usage_is_summed_exactly():
    tracker = UsageTracker()
    tracker.record(real(1000, 200))
    tracker.record(real(500, 100))
    summary = tracker.summary()
    assert summary["real_api_calls"] == 2
    assert summary["input_tokens"] == 1500
    assert summary["output_tokens"] == 300
    assert summary["total_tokens"] == 1800


def test_mock_calls_are_counted_separately_and_use_no_tokens():
    tracker = UsageTracker()
    tracker.record(mock())
    tracker.record(real(100, 50))
    summary = tracker.summary()
    assert summary["mock_calls"] == 1
    assert summary["real_api_calls"] == 1
    assert summary["input_tokens"] == 100  # the mock added nothing


def test_even_if_a_mock_result_carries_tokens_they_are_ignored():
    tracker = UsageTracker()
    tracker.record(GenerationResult("x", "mock", True, input_tokens=999, output_tokens=999))
    assert tracker.summary()["input_tokens"] == 0


def test_cost_is_none_when_pricing_is_not_configured():
    tracker = UsageTracker()
    tracker.record(real(1000, 200))
    summary = tracker.summary()
    assert summary["estimated_cost_usd"] is None
    assert summary["pricing_configured"] is False


def test_cost_formula_uses_per_million_token_prices():
    # Prices here are arbitrary TEST numbers, only to check the arithmetic.
    tracker = UsageTracker(price_input_per_mtok=2.0, price_output_per_mtok=10.0)
    tracker.record(real(1_000_000, 500_000))
    cost = tracker.summary()["estimated_cost_usd"]
    assert abs(cost - (2.0 + 5.0)) < 1e-9


def test_half_configured_pricing_counts_as_not_configured():
    tracker = UsageTracker(price_input_per_mtok=2.0)
    assert tracker.estimate_cost(1000, 1000) is None


def test_real_call_without_usage_data_is_reported_not_invented():
    tracker = UsageTracker(2.0, 10.0)
    tracker.record(real(None, None))
    summary = tracker.summary()
    assert summary["real_api_calls"] == 1
    assert summary["real_calls_missing_usage"] == 1
    assert summary["input_tokens"] == 0


def test_avoided_calls_are_counted():
    tracker = UsageTracker()
    tracker.record_avoided_call()
    tracker.record_avoided_call()
    assert tracker.summary()["llm_calls_avoided"] == 2


def test_empty_tracker_summary():
    summary = UsageTracker(1.0, 1.0).summary()
    assert summary["real_api_calls"] == 0 and summary["total_tokens"] == 0
