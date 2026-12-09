"""Token and cost tracking.

Rules of this module:
  * Tokens are ONLY taken from the Claude API response (response.usage). Nothing is estimated.
  * Mock answers use no tokens and are counted separately, never mixed into real usage.
  * Prices come from configuration. With no prices configured, cost is reported as None
    ("pricing not configured") - the app never guesses a price.
  * Cost = input_tokens / 1,000,000 * input_price + output_tokens / 1,000,000 * output_price.
    It is an ESTIMATE (it ignores discounts such as caching or batch processing).
"""

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass
class UsageRecord:
    timestamp: str
    model: str
    is_mock: bool
    input_tokens: int | None
    output_tokens: int | None


class UsageTracker:
    def __init__(self, price_input_per_mtok: float | None = None, price_output_per_mtok: float | None = None):
        self.price_input_per_mtok = price_input_per_mtok
        self.price_output_per_mtok = price_output_per_mtok
        self.records: list[UsageRecord] = []
        self.llm_calls_avoided = 0  # questions rejected/answered without calling the model

    @property
    def pricing_configured(self) -> bool:
        return self.price_input_per_mtok is not None and self.price_output_per_mtok is not None

    def record(self, result) -> None:
        """Store one generation result (a GenerationResult)."""
        self.records.append(
            UsageRecord(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                model=result.model,
                is_mock=result.is_mock,
                input_tokens=None if result.is_mock else result.input_tokens,
                output_tokens=None if result.is_mock else result.output_tokens,
            )
        )

    def record_avoided_call(self) -> None:
        self.llm_calls_avoided += 1

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        """Estimated US dollars for the given tokens, or None if prices are not configured."""
        if not self.pricing_configured:
            return None
        return (
            input_tokens / 1_000_000 * self.price_input_per_mtok
            + output_tokens / 1_000_000 * self.price_output_per_mtok
        )

    def summary(self) -> dict:
        real = [r for r in self.records if not r.is_mock]
        mock = [r for r in self.records if r.is_mock]
        with_usage = [r for r in real if r.input_tokens is not None and r.output_tokens is not None]
        input_tokens = sum(r.input_tokens for r in with_usage)
        output_tokens = sum(r.output_tokens for r in with_usage)
        return {
            "real_api_calls": len(real),
            "real_calls_missing_usage": len(real) - len(with_usage),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "estimated_cost_usd": self.estimate_cost(input_tokens, output_tokens),
            "pricing_configured": self.pricing_configured,
            "mock_calls": len(mock),
            "llm_calls_avoided": self.llm_calls_avoided,
            "models": sorted({r.model for r in real}),
        }
