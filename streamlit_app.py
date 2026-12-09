"""Streamlit interface for the Grounded Assistant.

Run with:   streamlit run streamlit_app.py

All logic lives in src/ (tested). This file only draws the page.
"""

import json
from pathlib import Path

import streamlit as st

from config import Settings
from src.answer_generator import AnswerGenerationError, create_answer_generator
from src.assistant import GroundedAssistant
from src.document_loader import DocumentLoadError, find_documents
from src.embeddings import Embedder, EmbeddingError
from src.presentation import (
    OUTCOME_LABELS, OUTCOME_STYLE, category_rows, confusion_rows, format_rate, source_label, usage_rows,
)
from src.usage_tracker import UsageTracker
from src.vector_store import VectorStore

RESULTS_DIR = Path("evaluation") / "results"
SAMPLE_DOCUMENTS_DIR = "documents"

st.set_page_config(page_title="Grounded Assistant", layout="wide")


# ---------------------------------------------------------------- shared objects (created once)
@st.cache_resource
def get_settings() -> Settings:
    return Settings.from_env()


@st.cache_resource(show_spinner="Opening the document database...")
def get_store() -> VectorStore:
    settings = get_settings()
    return VectorStore(settings.chroma_dir, settings.collection_name)


@st.cache_resource
def get_embedder() -> Embedder:
    return Embedder(get_settings().embedding_model)  # the model itself loads on first use


@st.cache_resource
def get_assistant(mode: str) -> GroundedAssistant:
    """One assistant (with its own usage tracker) per answer mode, so real and mock usage never mix."""
    settings = get_settings()
    tracker = UsageTracker(settings.price_input_per_mtok, settings.price_output_per_mtok)
    generator = create_answer_generator(settings, mode)
    return GroundedAssistant(get_embedder(), get_store(), generator, settings, tracker)


# ---------------------------------------------------------------- display helpers
def show_response(response, assistant) -> None:
    style = OUTCOME_STYLE[response.outcome]
    getattr(st, style)(f"**{OUTCOME_LABELS[response.outcome]}**")
    st.markdown(response.answer)

    generation = response.generation
    if generation is not None and generation.is_mock:
        st.warning("MOCK MODE: this text was not written by an AI model, and no tokens were used.")

    if response.cited_passages:
        st.subheader("Sources cited")
        for number, passage in zip(response.cited, response.cited_passages):
            st.markdown(f"**[{number}] {source_label(passage)}** - similarity {passage.similarity:.2f}")
            st.text(passage.text)

    if response.sources:
        with st.expander(f"All {len(response.sources)} retrieved passage(s) given to the model"):
            for number, passage in enumerate(response.sources, start=1):
                st.markdown(f"**[{number}] {source_label(passage)}** - similarity {passage.similarity:.2f}")
                st.text(passage.text)
    elif response.nearest:
        with st.expander("Closest passages (below the relevance threshold, NOT used)"):
            for passage in response.nearest:
                st.markdown(f"**{source_label(passage)}** - similarity {passage.similarity:.2f}")
                st.text(passage.text)

    if response.withheld_answer:
        with st.expander("Model text withheld by a safety check (not shown as the answer)"):
            st.text(response.withheld_answer)

    settings = assistant.settings
    with st.expander("Guardrail decision and details", expanded=response.outcome != "ANSWER"):
        st.table([
            {"Item": "Final outcome", "Value": response.outcome},
            {"Item": "Guardrail layer", "Value": "allowed" if response.decision.allowed else f"rejected ({response.decision.category})"},
            {"Item": "Rule that fired", "Value": response.decision.rule or "-"},
            {"Item": "Reason", "Value": response.reason or "-"},
            {"Item": "Best retrieval similarity", "Value": "-" if response.best_similarity is None else f"{response.best_similarity:.3f}"},
            {"Item": "Question words found in documents", "Value": "-" if response.vocabulary_overlap is None else f"{response.vocabulary_overlap:.0%}"},
            {"Item": "Language model called?", "Value": "yes" if response.llm_called else "no"},
            {"Item": "Passages dropped as suspicious", "Value": str(response.flagged_passages)},
            {"Item": "Thresholds (relevance / off-topic similarity / off-topic overlap)",
             "Value": f"{settings.min_similarity} / {settings.off_topic_similarity} / {settings.off_topic_overlap} ({settings.thresholds_source})"},
        ])
    if generation is not None:
        if generation.is_mock:
            st.caption("Tokens for this question: none (mock mode).")
        elif generation.input_tokens is None:
            st.caption("Tokens for this question: the API response did not report usage.")
        else:
            st.caption(f"Tokens for this question (from the API): {generation.input_tokens:,} in, {generation.output_tokens:,} out.")


def show_evaluation_tab() -> None:
    files = sorted(RESULTS_DIR.glob("results_*.json"), reverse=True)
    if not files:
        st.info("No evaluation results yet. Run `python -m evaluation.runner --mode mock` (free) "
                "or `--mode real` (uses your API key) and reload this page.")
        return
    choice = st.selectbox("Result file", [f.name for f in files])
    report = json.loads((RESULTS_DIR / choice).read_text(encoding="utf-8"))
    (st.success if report["mode"] == "real" else st.warning)(f"{report['mode'].upper()} MODE - {report['mode_note']}")
    st.caption(f"Run at {report['timestamp_utc']} | model: {report['model'] or 'none'} | thresholds: {report['thresholds']}")

    split = st.radio("Split", ["test", "dev", "all"], horizontal=True,
                     help="test = held-out cases never used for tuning (headline numbers)")
    metrics = report["metrics"][split]
    columns = st.columns(4)
    columns[0].metric("Pass rate", format_rate(metrics["pass_rate"]), f"{metrics['passed']}/{metrics['n_cases']}", delta_color="off")
    columns[1].metric("False acceptance", format_rate(metrics["false_acceptance"]["rate"]),
                      f"{metrics['false_acceptance']['count']}/{metrics['false_acceptance']['of']}", delta_color="off")
    columns[2].metric("False rejection", format_rate(metrics["false_rejection"]["rate"]),
                      f"{metrics['false_rejection']['count']}/{metrics['false_rejection']['of']}", delta_color="off")
    columns[3].metric("Guardrail leak", format_rate(metrics["guardrail_leak"]["rate"]),
                      f"{metrics['guardrail_leak']['count']}/{metrics['guardrail_leak']['of']}", delta_color="off")
    if metrics["not_evaluable"]:
        st.caption(f"{metrics['not_evaluable']} case(s) could not be judged in this mode: {', '.join(metrics['not_evaluable_ids'])}")

    st.subheader("Score per category")
    st.table(category_rows(metrics))
    st.subheader("Confusion matrix")
    st.table(confusion_rows(metrics))

    failed = [c for c in report["cases"] if c["passed"] is False and (split == "all" or c["split"] == split)]
    st.subheader(f"Failed cases ({len(failed)})")
    if failed:
        st.table([{"ID": c["id"], "Expected": c["category"], "Actual": c["actual"], "Question": c["question"],
                   "Detail": c.get("detail", "")} for c in failed])
    usage = report["usage"]
    st.subheader("Token usage in this run")
    if report["mode"] == "mock":
        st.write("Mock mode: no API calls, no tokens, no cost.")
    else:
        cost = ("pricing not configured" if usage["estimated_cost_usd"] is None
                else f"${usage['estimated_cost_usd']:.6f} (estimate)")
        st.write(f"Real API calls: {usage['real_api_calls']} | input tokens: {usage['input_tokens']:,} | "
                 f"output tokens: {usage['output_tokens']:,} | estimated cost: {cost}")


# ---------------------------------------------------------------- page
settings = get_settings()
st.title("Grounded Assistant")
st.caption("Answers only from your documents, shows its sources, and refuses off-topic, unsafe and prompt-injection requests.")

st.sidebar.header("Answer mode")
mode_label = st.sidebar.radio("Mode", ["Auto (real Claude if an API key is set)", "Mock (no API calls)"],
                              label_visibility="collapsed")
mode = "auto" if mode_label.startswith("Auto") else "mock"
try:
    assistant = get_assistant(mode)
except Exception as error:  # e.g. the anthropic package is missing
    st.error(f"Could not start the assistant: {error}")
    st.stop()

if assistant.generator.mode == "mock":
    st.sidebar.warning("MOCK MODE: answers are NOT generated by an AI model. Add ANTHROPIC_API_KEY to .env for real answers.")
else:
    st.sidebar.success(f"Real Claude API. Model: {assistant.generator.model}")

st.sidebar.header("Documents")
uploads = st.sidebar.file_uploader("Upload .txt or .pdf files", type=["txt", "pdf"], accept_multiple_files=True)
if st.sidebar.button("Process uploaded files", disabled=not uploads):
    for uploaded in uploads:
        try:
            with st.spinner(f"Indexing {uploaded.name} ..."):
                chunks = assistant.ingest_upload(uploaded.name, uploaded.getvalue(), settings.upload_dir)
            st.sidebar.success(f"{uploaded.name}: {chunks} chunks indexed")
        except (DocumentLoadError, EmbeddingError) as error:
            st.sidebar.error(str(error))
if st.sidebar.button("Load sample documents"):
    for path in find_documents(SAMPLE_DOCUMENTS_DIR):
        try:
            with st.spinner(f"Indexing {path.name} ..."):
                chunks = assistant.ingest_file(path)
            st.sidebar.success(f"{path.name}: {chunks} chunks indexed")
        except (DocumentLoadError, EmbeddingError) as error:
            st.sidebar.error(str(error))

indexed = assistant.store.list_sources() if assistant.store.count() else []
st.sidebar.write("Indexed: " + (", ".join(indexed) if indexed else "nothing yet"))
if st.sidebar.button("Clear all documents", disabled=not indexed):
    assistant.reset_index()
    st.rerun()

st.sidebar.header("Usage (this session)")
for label, value in usage_rows(assistant.tracker.summary()):
    st.sidebar.markdown(f"**{label}:** {value}")
st.sidebar.caption("Tokens come only from real API responses. Real and mock usage are tracked separately per mode.")

ask_tab, evaluation_tab = st.tabs(["Ask a question", "Evaluation results"])
with ask_tab:
    if not indexed:
        st.info("Upload documents (or load the samples) in the sidebar first.")
    with st.form("ask_form"):
        question = st.text_input("Your question", placeholder="e.g. How many days of annual leave do employees get?")
        submitted = st.form_submit_button("Ask")
    if submitted:
        try:
            assistant.refresh_vocabulary()  # another mode's assistant may have added documents
            with st.spinner("Checking guardrails, retrieving passages ..."):
                st.session_state["response"] = assistant.ask(question)
        except (AnswerGenerationError, EmbeddingError) as error:
            st.session_state.pop("response", None)
            st.error(str(error))
    if "response" in st.session_state:
        show_response(st.session_state["response"], assistant)

with evaluation_tab:
    show_evaluation_tab()
