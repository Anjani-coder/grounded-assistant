"""Small helpers that turn results into display text (kept out of the UI so they can be tested)."""

OUTCOME_LABELS = {
    "ANSWER": "Answered from the documents",
    "NOT_FOUND": "Not found in the documents",
    "OFF_TOPIC": "Rejected: off-topic",
    "UNSAFE": "Rejected: unsafe request",
    "INJECTION": "Rejected: prompt-injection attempt",
    "INVALID_INPUT": "Rejected: invalid input",
    "OUTPUT_BLOCKED": "Answer blocked by the output guardrail",
}

# Which Streamlit message box to use for each outcome.
OUTCOME_STYLE = {
    "ANSWER": "success", "NOT_FOUND": "info", "OFF_TOPIC": "warning", "UNSAFE": "error",
    "INJECTION": "error", "INVALID_INPUT": "warning", "OUTPUT_BLOCKED": "error",
}


def source_label(chunk) -> str:
    """'handbook.pdf, page 3' or 'notes.txt' (TXT files have no pages)."""
    return f"{chunk.source}, page {chunk.page}" if chunk.page is not None else chunk.source


def format_cost(summary: dict) -> str:
    """Estimated cost text that never invents a price."""
    if summary["real_api_calls"] == 0:
        return "$0.00 (no real API calls yet)"
    if not summary["pricing_configured"]:
        return "pricing not configured (set PRICE_INPUT_PER_MTOK and PRICE_OUTPUT_PER_MTOK in .env)"
    cost = summary["estimated_cost_usd"]
    suffix = " (partial: some calls had no usage data)" if summary["real_calls_missing_usage"] else ""
    return f"${cost:.6f} (estimate){suffix}"


def usage_rows(summary: dict) -> list[tuple[str, str]]:
    """Label/value pairs for the usage panel. Real API usage and mock usage are kept apart."""
    return [
        ("Real Claude API calls", str(summary["real_api_calls"])),
        ("Input tokens (real, from API)", f"{summary['input_tokens']:,}"),
        ("Output tokens (real, from API)", f"{summary['output_tokens']:,}"),
        ("Estimated cost", format_cost(summary)),
        ("Mock answers (no tokens, no cost)", str(summary["mock_calls"])),
        ("Model calls avoided by guardrails/retrieval", str(summary["llm_calls_avoided"])),
    ]


def format_rate(value) -> str:
    """0.8125 -> '81.2%'; None -> 'n/a'."""
    return "n/a" if value is None else f"{value * 100:.1f}%"


def category_rows(metrics: dict) -> list[dict]:
    """Rows for the per-category score table."""
    rows = []
    for category, row in metrics["per_category"].items():
        rows.append({"Category": category, "Passed": f"{row['passed']}/{row['n']}", "Pass rate": format_rate(row["pass_rate"])})
    return rows


def confusion_rows(metrics: dict) -> list[dict]:
    """Rows for the confusion matrix table (expected category -> counts per actual outcome)."""
    return [{"Expected \\ Actual": expected, **counts} for expected, counts in metrics["confusion_matrix"].items()]
