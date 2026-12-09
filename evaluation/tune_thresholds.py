"""Tune the three scope thresholds on the DEV split only (never the test split).

  python -m evaluation.tune_thresholds

It needs no API key and makes no model calls. It tries many threshold combinations and keeps
the best one for the dev cases (preferring the middle of the best range, which is less fragile).
The result is saved to evaluation/tuned_thresholds.json and used automatically afterwards.
"""

import itertools
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from config import TUNED_THRESHOLDS_FILE, Settings
from evaluation.metrics import fact_matches
from evaluation.runner import CORPUS_DIR, ingest_corpus, load_dataset
from src.guardrails import ALLOWED
from src.assistant import ANSWER, CANDIDATE, NOT_FOUND, build_assistant, predict_pre_llm_outcome

MIN_SIM_GRID = [round(0.10 + 0.025 * i, 3) for i in range(0, 21)]     # 0.10 ... 0.60
OFF_SIM_GRID = [round(0.00 + 0.025 * i, 3) for i in range(0, 17)]     # 0.00 ... 0.40
OFF_OVERLAP_GRID = [0.0, 0.2, 0.25, 0.34, 0.4, 0.5, 0.6]


def select_dev_cases(cases: list[dict]) -> list[dict]:
    """Only the dev split may be used for tuning. The test split stays untouched."""
    return [case for case in cases if case["split"] == "dev"]


def collect_signals(assistant, cases: list[dict]) -> list[dict]:
    """For each case, gather the numbers the decision is based on (no LLM involved)."""
    rows = []
    for case in cases:
        analysis = assistant.analyse(case["question"])
        rows.append({
            "case": case,
            "rule_outcome": analysis.outcome if analysis.reason.startswith("rule:") else None,
            "best": analysis.best_similarity or 0.0,
            "overlap": analysis.vocabulary_overlap or 0.0,
            "candidates": analysis.candidates,
        })
    return rows


def score_combination(rows: list[dict], min_sim: float, off_sim: float, off_overlap: float) -> float:
    """Score the dev cases as they would be handled BEFORE the model call.

    1 point for a correct decision. A NOT_FOUND question that is passed on to the model gets
    half a point, because a real model can still answer "not available". Anything else is 0.
    """
    correct = 0.0
    for row in rows:
        case = row["case"]
        if row["rule_outcome"] is not None:
            predicted = row["rule_outcome"]
        else:
            predicted = predict_pre_llm_outcome(ALLOWED, row["best"], row["overlap"], min_sim, off_sim, off_overlap)
        if case["category"] == ANSWER:
            # correct only if it reaches the model AND the needed fact is in a relevant retrieved passage
            relevant_text = " ".join(c.text for c in row["candidates"] if c.similarity >= min_sim)
            facts_ok = all(fact_matches(relevant_text, f) for f in case.get("expected_facts", []))
            correct += float(predicted == CANDIDATE and facts_ok)
        elif case["category"] == NOT_FOUND:
            correct += 1.0 if predicted == NOT_FOUND else 0.5 if predicted == CANDIDATE else 0.0
        else:
            correct += float(predicted == case["category"])
    return correct


def grid_search(rows: list[dict]) -> dict:
    """Find the best (min_similarity, off_topic_similarity, off_topic_overlap) on the given rows."""
    scored = []
    for min_sim, off_sim, off_overlap in itertools.product(MIN_SIM_GRID, OFF_SIM_GRID, OFF_OVERLAP_GRID):
        if off_sim > min_sim:  # the off-topic line must not be above the relevance line
            continue
        scored.append((score_combination(rows, min_sim, off_sim, off_overlap), min_sim, off_sim, off_overlap))
    best_score = max(score for score, *_ in scored)
    best = [combo[1:] for combo in scored if combo[0] == best_score]
    # Choose the best combination closest to the average of all equally good ones (middle of the plateau).
    mean = [sum(values) / len(best) for values in zip(*best)]
    chosen = min(best, key=lambda combo: sum((a - b) ** 2 for a, b in zip(combo, mean)))
    return {
        "min_similarity": chosen[0], "off_topic_similarity": chosen[1], "off_topic_overlap": chosen[2],
        "dev_score": best_score, "dev_total": len(rows), "equally_good_combinations": len(best),
    }


def main() -> int:
    settings = Settings.from_env()
    dev_cases = select_dev_cases(load_dataset())  # NEVER the test split
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
        assistant = build_assistant(settings, mode="mock", persist_dir=temp_dir)
        ingest_corpus(assistant, CORPUS_DIR)
        rows = collect_signals(assistant, dev_cases)
    result = grid_search(rows)
    result.update({
        "tuned_on": "dev split only",
        "embedding_model": settings.embedding_model,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    Path(TUNED_THRESHOLDS_FILE).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved to {TUNED_THRESHOLDS_FILE}")
    if result["dev_score"] < result["dev_total"]:
        print("Note: the dev score is below the maximum, so some dev cases are not handled perfectly before the model call. "
              "That is expected for hard cases; the full evaluation shows the details.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
