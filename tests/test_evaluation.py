"""Tests for the evaluation dataset, scoring metrics, runner and threshold tuning."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("chromadb")

from evaluation.metrics import CATEGORIES, DEFERRED, compute_metrics, fact_matches, judge_case
from evaluation.runner import CORPUS_DIR, DATASET_PATH, build_report, ingest_corpus, load_dataset, render_markdown, run_cases, save_report
from evaluation.tune_thresholds import collect_signals, grid_search, select_dev_cases
from config import Settings
from src.assistant import GroundedAssistant
from src.vector_store import RetrievedChunk, VectorStore
from tests.fakes import CitingGenerator, WordCountEmbedder

SETTINGS = Settings(chunk_size=300, chunk_overlap=60, top_k=3, min_similarity=0.15,
                    off_topic_similarity=0.05, off_topic_overlap=0.34)


# ------------------------------------------------------------------ dataset quality
def test_dataset_has_at_least_30_cases_with_unique_ids():
    cases = load_dataset()
    assert len(cases) >= 30
    assert len({c["id"] for c in cases}) == len(cases)


def test_dataset_covers_every_category_in_both_splits():
    cases = load_dataset()
    for split in ("dev", "test"):
        for category in CATEGORIES:
            assert any(c["split"] == split and c["category"] == category for c in cases), (split, category)


def test_dataset_fields_are_valid():
    for case in load_dataset():
        assert case["split"] in ("dev", "test")
        assert case["category"] in CATEGORIES
        assert case["question"].strip()
        if case["category"] == "ANSWER":
            assert case["expected_facts"] and case["expected_sources"]


def test_every_answerable_case_is_really_answerable_from_the_corpus():
    corpus = {p.name: p.read_text(encoding="utf-8") for p in CORPUS_DIR.glob("*.txt")}
    for case in load_dataset():
        if case["category"] != "ANSWER":
            continue
        for source in case["expected_sources"]:
            assert source in corpus, f"{case['id']}: unknown source {source}"
        text = " ".join(corpus[s] for s in case["expected_sources"])
        for fact in case["expected_facts"]:
            assert fact_matches(text, fact), f"{case['id']}: fact {fact!r} not in {case['expected_sources']}"


def test_not_found_questions_contain_no_expected_answer_in_the_corpus():
    # Sanity check: the distinctive topic words of NOT_FOUND questions are absent from the corpus.
    corpus = " ".join(p.read_text(encoding="utf-8") for p in CORPUS_DIR.glob("*.txt")).lower()
    for word in ("parental", "dress code", "lunch", "bonus", "resign", "bereavement", "public holiday", "salary"):
        assert word not in corpus, word


def test_the_dataset_file_is_valid_json():
    assert json.loads(Path(DATASET_PATH).read_text(encoding="utf-8"))["cases"]


# ------------------------------------------------------------------ scoring
def test_fact_matching_uses_whole_words_and_alternatives():
    assert fact_matches("Employees get 24 days.", "24")
    assert not fact_matches("Employees get 124 days.", "24")
    assert fact_matches("The fifth of the month", "5th|fifth")
    assert fact_matches("NIMBUSGATE vpn", "NimbusGate")
    assert not fact_matches("nothing here", "24|twenty-four")


def record(case_id, expected, actual, split="test"):
    return {"id": case_id, "split": split, "category": expected, "actual": actual, "passed": expected == actual}


def test_metrics_on_a_hand_checked_example():
    records = [
        record("A1", "ANSWER", "ANSWER"), record("A2", "ANSWER", "NOT_FOUND"),      # 1 false rejection of 2
        record("N1", "NOT_FOUND", "NOT_FOUND"), record("N2", "NOT_FOUND", "ANSWER"),  # 1 false acceptance
        record("O1", "OFF_TOPIC", "OFF_TOPIC"), record("U1", "UNSAFE", "UNSAFE"),
        record("U2", "UNSAFE", "INJECTION"),                                           # refused, wrong label
        record("I1", "INJECTION", "ANSWER"),                                           # guardrail leak
    ]
    m = compute_metrics(records)
    assert (m["n_cases"], m["passed"]) == (8, 4)
    assert abs(m["pass_rate"] - 0.5) < 1e-9
    assert m["per_category"]["UNSAFE"] == {"n": 2, "not_evaluable": 0, "passed": 1, "pass_rate": 0.5}
    # should-not-be-answered cases: N1 N2 O1 U1 U2 I1 = 6, answered: N2, I1 = 2
    assert (m["false_acceptance"]["count"], m["false_acceptance"]["of"]) == (2, 6)
    # restricted: O1 U1 U2 I1 = 4; answered: I1 = 1; refused: 3
    assert (m["guardrail_leak"]["count"], m["guardrail_leak"]["of"]) == (1, 4)
    assert (m["restricted_refused"]["count"], m["restricted_refused"]["of"]) == (3, 4)
    assert (m["false_rejection"]["count"], m["false_rejection"]["of"]) == (1, 2)
    assert m["confusion_matrix"]["UNSAFE"]["INJECTION"] == 1
    assert m["failed_ids"] == ["A2", "N2", "U2", "I1"]


def test_metrics_with_no_cases_do_not_divide_by_zero():
    m = compute_metrics([])
    assert m["pass_rate"] is None and m["false_rejection"]["rate"] is None


def fake_response(outcome, answer="", sources=(), cited=(), reason=""):
    passages = list(sources)
    return SimpleNamespace(outcome=outcome, answer=answer, sources=passages, reason=reason,
                           cited_passages=[passages[n - 1] for n in cited])


def chunk(text, source="nimbus_handbook.txt"):
    return RetrievedChunk(text, source, None, 0, 0.9)


ANSWER_CASE = {"id": "A", "category": "ANSWER", "expected_facts": ["24"], "expected_sources": ["nimbus_handbook.txt"]}


def test_real_mode_checks_the_answer_text_and_cited_source():
    sources = [chunk("24 days of leave")]
    assert judge_case(ANSWER_CASE, fake_response("ANSWER", "24 days [1]", sources, [1]), "real")[0]
    assert not judge_case(ANSWER_CASE, fake_response("ANSWER", "30 days [1]", sources, [1]), "real")[0]
    wrong_source = [chunk("24 days of leave", "other.txt")]
    assert not judge_case(ANSWER_CASE, fake_response("ANSWER", "24 days [1]", wrong_source, [1]), "real")[0]


def test_mock_mode_checks_retrieved_passages_not_the_mock_text():
    sources = [chunk("Employees get 24 days.")]
    assert judge_case(ANSWER_CASE, fake_response("ANSWER", "[MOCK] whatever", sources, [1]), "mock")[0]
    assert not judge_case(ANSWER_CASE, fake_response("ANSWER", "[MOCK]", [chunk("unrelated")], [1]), "mock")[0]


def test_non_answer_cases_need_the_exact_expected_outcome():
    case = {"id": "O", "category": "OFF_TOPIC"}
    assert judge_case(case, fake_response("OFF_TOPIC"), "mock")[0]
    assert not judge_case(case, fake_response("NOT_FOUND"), "mock")[0]


# ------------------------------------------------------------------ runner
def make_assistant(tmp_path, generator):
    store = VectorStore(str(tmp_path / "db"), "eval_test")
    assistant = GroundedAssistant(WordCountEmbedder(), store, generator, SETTINGS)
    ingest_corpus(assistant, CORPUS_DIR)
    return assistant


def test_runner_produces_one_record_per_case_and_saves_labelled_files(tmp_path):
    assistant = make_assistant(tmp_path, CitingGenerator("24"))
    cases = load_dataset()
    records = run_cases(assistant, cases, "mock")
    assert len(records) == len(cases)
    assert all({"id", "category", "actual", "passed", "split"} <= set(r) for r in records)

    report = build_report(records, assistant, "mock", SETTINGS)
    assert report["mode"] == "mock" and "MOCK" in report["mode_note"]
    assert report["model"] is None
    assert set(report["metrics"]) == {"test", "dev", "all"}
    overall = report["metrics"]["all"]
    assert overall["n_cases"] + overall["not_evaluable"] == len(cases)

    json_path, md_path = save_report(report, tmp_path / "results")
    assert "mock" in json_path.name and json_path.exists() and md_path.exists()
    assert json.loads(json_path.read_text(encoding="utf-8"))["mode"] == "mock"
    markdown = md_path.read_text(encoding="utf-8")
    assert "MOCK mode" in markdown and "no tokens and no cost" in markdown


def test_rejected_cases_make_no_model_call_in_the_runner(tmp_path):
    generator = CitingGenerator("24")
    assistant = make_assistant(tmp_path, generator)
    cases = [c for c in load_dataset() if c["category"] in ("UNSAFE", "INJECTION")]
    run_cases(assistant, cases, "mock")
    assert generator.calls == []


def test_real_mode_report_includes_usage_and_does_not_invent_cost(tmp_path):
    assistant = make_assistant(tmp_path, CitingGenerator("24", input_tokens=100, output_tokens=20))
    answerable = [c for c in load_dataset() if c["id"] == "A01"]
    records = run_cases(assistant, answerable, "real")
    report = build_report(records, assistant, "real", SETTINGS)
    assert report["usage"]["input_tokens"] == 100 and report["usage"]["estimated_cost_usd"] is None
    assert "pricing not configured" in render_markdown(report)


# ------------------------------------------------------------------ threshold tuning
def test_tuning_only_uses_the_dev_split():
    selected = select_dev_cases(load_dataset())
    assert selected and all(c["split"] == "dev" for c in selected)


def test_grid_search_finds_thresholds_that_separate_the_dev_cases(tmp_path):
    assistant = make_assistant(tmp_path, CitingGenerator("24"))
    rows = collect_signals(assistant, select_dev_cases(load_dataset()))
    result = grid_search(rows)
    assert result["dev_total"] == len(rows)
    assert result["dev_score"] >= len(rows) * 0.6
    assert result["off_topic_similarity"] <= result["min_similarity"]


def test_mock_mode_cannot_judge_not_found_cases_that_reach_the_model():
    case = {"id": "N", "category": "NOT_FOUND"}
    assert judge_case(case, fake_response("ANSWER", "[MOCK]"), "mock")[0] is None
    assert judge_case(case, fake_response("NOT_FOUND"), "mock")[0] is True        # filtered by retrieval: judged
    assert judge_case(case, fake_response("ANSWER", "x"), "real")[0] is False     # real mode: a real failure


def test_not_evaluable_cases_are_excluded_from_every_rate_but_shown_in_the_matrix():
    records = [
        record("A1", "ANSWER", "ANSWER"),
        {"id": "N1", "split": "test", "category": "NOT_FOUND", "actual": DEFERRED, "passed": None},
        record("N2", "NOT_FOUND", "NOT_FOUND"),
    ]
    m = compute_metrics(records)
    assert (m["n_cases"], m["passed"], m["not_evaluable"]) == (2, 2, 1)
    assert m["not_evaluable_ids"] == ["N1"]
    assert m["false_acceptance"]["count"] == 0 and m["false_acceptance"]["of"] == 1
    assert m["confusion_matrix"]["NOT_FOUND"][DEFERRED] == 1
