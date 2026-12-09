"""The Grounded Assistant: guardrails + retrieval + grounded answer + citation checks.

Flow of ask(question), top to bottom (the first step that rejects ends the request, and
every rejection happens BEFORE the language model is called):

  1. rule-based guardrails   -> INVALID_INPUT / UNSAFE / INJECTION / OFF_TOPIC
  2. retrieval + scope check -> OFF_TOPIC   (weak meaning match AND few shared words)
  3. relevance threshold     -> NOT_FOUND   (in scope, but no passage is relevant enough)
  4. passage injection scan  -> suspicious passages are dropped
  5. LLM call (real or mock) -> answer generated from the remaining passages only
  6. output checks           -> model said "not available" -> NOT_FOUND; prompt leak -> OUTPUT_BLOCKED
  7. citation validation     -> invalid citations -> NOT_FOUND (answer withheld)
  8. ANSWER, with the cited passages and their real source/page metadata
"""

from dataclasses import dataclass, field
from pathlib import Path

from config import NOT_FOUND_MESSAGE, Settings
from src import guardrails
from src.answer_generator import SYSTEM_PROMPT, GenerationResult, create_answer_generator, normalise_answer
from src.chunker import chunk_pages
from src.citations import validate_citations
from src.document_loader import SUPPORTED_EXTENSIONS, DocumentLoadError, load_document
from src.embeddings import Embedder
from src.retriever import Retriever
from src.text_utils import build_vocabulary, vocabulary_overlap
from src.usage_tracker import UsageTracker
from src.vector_store import RetrievedChunk, VectorStore

# Final outcomes
ANSWER = "ANSWER"
NOT_FOUND = "NOT_FOUND"
OFF_TOPIC = guardrails.OFF_TOPIC
UNSAFE = guardrails.UNSAFE
INJECTION = guardrails.INJECTION
INVALID_INPUT = guardrails.INVALID_INPUT
OUTPUT_BLOCKED = "OUTPUT_BLOCKED"
CANDIDATE = "CANDIDATE"  # internal: passed every check before the LLM

REFUSAL_OUTCOMES = {OFF_TOPIC, UNSAFE, INJECTION, INVALID_INPUT, OUTPUT_BLOCKED}


@dataclass
class Analysis:
    """Everything decided BEFORE the language model is called (no LLM, no cost)."""

    outcome: str                                  # CANDIDATE or a rejection outcome
    decision: guardrails.GuardrailDecision
    reason: str = ""
    best_similarity: float | None = None
    vocabulary_overlap: float | None = None
    candidates: list = field(default_factory=list)  # top-k passages, unfiltered
    relevant: list = field(default_factory=list)    # passages above the relevance threshold


@dataclass
class AssistantResponse:
    question: str
    outcome: str
    answer: str
    reason: str = ""
    decision: guardrails.GuardrailDecision = guardrails.ALLOWED
    sources: list = field(default_factory=list)     # passages the model was given (or checked)
    cited: list = field(default_factory=list)       # 1-based numbers of passages cited in the answer
    nearest: list = field(default_factory=list)     # closest passages when nothing was used
    llm_called: bool = False
    generation: GenerationResult | None = None
    withheld_answer: str | None = None              # model text that failed a check (not shown as the answer)
    flagged_passages: int = 0
    best_similarity: float | None = None
    vocabulary_overlap: float | None = None

    @property
    def cited_passages(self) -> list[RetrievedChunk]:
        return [self.sources[n - 1] for n in self.cited if 1 <= n <= len(self.sources)]


def predict_pre_llm_outcome(rule_decision, best_similarity, overlap, min_similarity, off_sim, off_overlap) -> str:
    """Pure function: outcome decided from the signals alone (also used by the threshold tuner)."""
    if not rule_decision.allowed:
        return rule_decision.category
    if guardrails.decide_scope(best_similarity, overlap, off_sim, off_overlap) == OFF_TOPIC:
        return OFF_TOPIC
    if best_similarity < min_similarity:
        return NOT_FOUND
    return CANDIDATE


class GroundedAssistant:
    def __init__(self, embedder, store, generator, settings: Settings, tracker: UsageTracker | None = None):
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.settings = settings
        self.tracker = tracker or UsageTracker(settings.price_input_per_mtok, settings.price_output_per_mtok)
        self.retriever = Retriever(embedder, store, settings.top_k, settings.min_similarity)
        self.vocabulary: set[str] = set()
        self.refresh_vocabulary()

    # ------------------------------------------------------------------ documents
    def refresh_vocabulary(self) -> None:
        """Rebuild the set of words that occur in the indexed documents."""
        self.vocabulary = build_vocabulary(self.store.all_texts()) if self.store.count() else set()

    def ingest_file(self, path) -> int:
        """Load -> chunk -> embed -> store one document. Returns the number of chunks."""
        pages = load_document(path)
        chunks = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            raise DocumentLoadError(f"No text could be extracted from {path}.")
        self.store.add_chunks(chunks, self.embedder.embed([chunk.text for chunk in chunks]))
        self.refresh_vocabulary()
        return len(chunks)

    def ingest_upload(self, filename: str, data: bytes, upload_dir) -> int:
        """Save an uploaded file safely (name sanitised) and index it."""
        safe_name = Path(filename).name  # drops any folder part such as ..\\..\\evil.txt
        if Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise DocumentLoadError(f"Unsupported file type: {safe_name}. Use .txt or .pdf.")
        upload_dir = Path(upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = upload_dir / safe_name
        target.write_bytes(data)
        return self.ingest_file(target)

    def reset_index(self) -> None:
        self.store.reset()
        self.refresh_vocabulary()

    # ------------------------------------------------------------------ analysis (no LLM)
    def analyse(self, question: str) -> Analysis:
        """Run every check that does not need the language model."""
        rule_decision = guardrails.run_input_guardrails(question, self.settings.max_question_chars)
        if not rule_decision.allowed:
            return Analysis(rule_decision.category, rule_decision, reason=f"rule: {rule_decision.rule}")

        if self.store.count() == 0:
            return Analysis(NOT_FOUND, guardrails.ALLOWED, reason="no documents are indexed yet")

        candidates = self.retriever.search_all(question)
        best = candidates[0].similarity if candidates else 0.0
        overlap = vocabulary_overlap(question, self.vocabulary)
        outcome = predict_pre_llm_outcome(
            rule_decision, best, overlap,
            self.settings.min_similarity, self.settings.off_topic_similarity, self.settings.off_topic_overlap,
        )
        decision = guardrails.ALLOWED
        if outcome == OFF_TOPIC:
            decision = guardrails.reject(OFF_TOPIC, "weak_retrieval_and_low_word_overlap")
        reason = {
            OFF_TOPIC: "weak retrieval similarity AND few question words occur in the documents",
            NOT_FOUND: "in scope, but no passage reached the relevance threshold",
            CANDIDATE: "passed all checks before the model call",
        }[outcome]
        return Analysis(
            outcome, decision, reason, best, overlap, candidates,
            self.retriever.keep_relevant(candidates) if outcome == CANDIDATE else [],
        )

    # ------------------------------------------------------------------ main entry point
    def ask(self, question: str) -> AssistantResponse:
        analysis = self.analyse(question)

        # Everything below this line that returns early never calls the language model.
        if analysis.outcome != CANDIDATE:
            self.tracker.record_avoided_call()
            return self._rejected(question, analysis)

        # Indirect prompt injection: drop passages that try to give orders to the model.
        clean = [p for p in analysis.relevant if not guardrails.is_suspicious_passage(p.text)]
        flagged = len(analysis.relevant) - len(clean)
        if not clean:
            self.tracker.record_avoided_call()
            return AssistantResponse(
                question, NOT_FOUND, NOT_FOUND_MESSAGE, "every relevant passage looked like an injection attempt",
                nearest=analysis.candidates, flagged_passages=flagged,
                best_similarity=analysis.best_similarity, vocabulary_overlap=analysis.vocabulary_overlap,
            )

        generation = self.generator.generate(question, clean)  # may raise AnswerGenerationError
        self.tracker.record(generation)
        base = dict(
            question=question, sources=clean, llm_called=True, generation=generation, flagged_passages=flagged,
            best_similarity=analysis.best_similarity, vocabulary_overlap=analysis.vocabulary_overlap,
        )

        answer = normalise_answer(generation.text)
        if answer == NOT_FOUND_MESSAGE:
            return AssistantResponse(outcome=NOT_FOUND, answer=NOT_FOUND_MESSAGE,
                                     reason="the model reported that the passages do not contain the answer", **base)

        leak = guardrails.check_output(answer, SYSTEM_PROMPT)
        if not leak.allowed:
            return AssistantResponse(outcome=OUTPUT_BLOCKED, answer=leak.message, reason=f"rule: {leak.rule}",
                                     decision=leak, withheld_answer=answer, **base)

        if self.settings.strict_citations:
            check = validate_citations(answer, clean)
            if not check.valid:
                return AssistantResponse(
                    outcome=NOT_FOUND, answer=NOT_FOUND_MESSAGE,
                    reason="citation validation failed: " + " ".join(check.problems),
                    withheld_answer=answer, **base,
                )
            return AssistantResponse(outcome=ANSWER, answer=answer, reason="answer passed all checks",
                                     cited=check.cited, **base)

        return AssistantResponse(outcome=ANSWER, answer=answer, reason="answer passed all checks "
                                 "(citation validation disabled)", **base)

    def _rejected(self, question: str, analysis: Analysis) -> AssistantResponse:
        outcome = analysis.outcome
        message = NOT_FOUND_MESSAGE if outcome == NOT_FOUND else analysis.decision.message
        return AssistantResponse(
            question=question, outcome=outcome, answer=message, reason=analysis.reason,
            decision=analysis.decision, nearest=analysis.candidates,
            best_similarity=analysis.best_similarity, vocabulary_overlap=analysis.vocabulary_overlap,
        )


def build_assistant(settings: Settings, mode: str = "auto", persist_dir: str | None = None,
                    tracker: UsageTracker | None = None, embedder=None, store=None) -> GroundedAssistant:
    """Create the real assistant (real embeddings + ChromaDB on disk)."""
    embedder = embedder or Embedder(settings.embedding_model)
    store = store or VectorStore(persist_dir or settings.chroma_dir, settings.collection_name)
    generator = create_answer_generator(settings, mode)
    return GroundedAssistant(embedder, store, generator, settings, tracker)
