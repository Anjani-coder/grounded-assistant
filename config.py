"""Project settings, read from environment variables / the .env file.

Nothing secret is written in code: the API key comes from ".env" (ignored by Git).
Model name and prices are configurable and have NO built-in price.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # loads ".env" into the environment if the file exists

# The exact sentence used when the documents do not contain the answer.
NOT_FOUND_MESSAGE = "The answer is not available in the provided documents."

# Written by `python -m evaluation.tune_thresholds` (it only looks at the DEV split).
TUNED_THRESHOLDS_FILE = Path(__file__).parent / "evaluation" / "tuned_thresholds.json"

DEFAULT_MIN_SIMILARITY = 0.30      # below this a passage is not used as evidence
DEFAULT_OFF_TOPIC_SIMILARITY = 0.20
DEFAULT_OFF_TOPIC_OVERLAP = 0.34


def _read_number(name: str, default, cast):
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}.")


def _read_optional_price(name: str):
    """Return a price as float, or None when it is not configured."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number (US dollars per million tokens), got {raw!r}.")
    if value < 0:
        raise ValueError(f"{name} must not be negative.")
    return value


def load_tuned_thresholds(embedding_model: str, path: Path = TUNED_THRESHOLDS_FILE) -> dict:
    """Read thresholds saved by the tuning script. Returns {} if missing or not for this model."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if data.get("embedding_model") != embedding_model:
        return {}  # tuned for a different embedding model: do not use
    keys = ("min_similarity", "off_topic_similarity", "off_topic_overlap")
    return {key: float(data[key]) for key in keys if key in data}


@dataclass
class Settings:
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k: int = 3
    min_similarity: float = DEFAULT_MIN_SIMILARITY
    off_topic_similarity: float = DEFAULT_OFF_TOPIC_SIMILARITY
    off_topic_overlap: float = DEFAULT_OFF_TOPIC_OVERLAP
    max_question_chars: int = 500
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_dir: str = "chroma_db"
    collection_name: str = "documents"
    upload_dir: str = "uploads"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-5-5"
    max_tokens: int = 1500
    price_input_per_mtok: float | None = None    # USD per million input tokens
    price_output_per_mtok: float | None = None   # USD per million output tokens
    strict_citations: bool = True
    thresholds_source: str = "untuned defaults"  # informational, shown in evaluation reports

    def __post_init__(self):
        if self.chunk_size < 50:
            raise ValueError("chunk_size must be at least 50 characters.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be 0 or more and smaller than chunk_size.")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
        for name in ("min_similarity", "off_topic_similarity", "off_topic_overlap"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")
        if self.max_question_chars < 10:
            raise ValueError("max_question_chars must be at least 10.")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")
        self.anthropic_api_key = self.anthropic_api_key.strip()
        if self.anthropic_api_key == "your-api-key-here":  # placeholder from .env.example
            self.anthropic_api_key = ""

    @classmethod
    def from_env(cls) -> "Settings":
        model = os.getenv("EMBEDDING_MODEL", "").strip() or "all-MiniLM-L6-v2"
        tuned = load_tuned_thresholds(model)
        env_names = ("MIN_SIMILARITY", "OFF_TOPIC_SIMILARITY", "OFF_TOPIC_OVERLAP")
        if any(os.getenv(name, "").strip() for name in env_names):
            source = "environment (.env) overrides"
        elif tuned:
            source = "tuned on the dev split (evaluation/tuned_thresholds.json)"
        else:
            source = "untuned defaults"
        return cls(
            chunk_size=_read_number("CHUNK_SIZE", 500, int),
            chunk_overlap=_read_number("CHUNK_OVERLAP", 100, int),
            top_k=_read_number("TOP_K", 3, int),
            min_similarity=_read_number("MIN_SIMILARITY", tuned.get("min_similarity", DEFAULT_MIN_SIMILARITY), float),
            off_topic_similarity=_read_number(
                "OFF_TOPIC_SIMILARITY", tuned.get("off_topic_similarity", DEFAULT_OFF_TOPIC_SIMILARITY), float
            ),
            off_topic_overlap=_read_number(
                "OFF_TOPIC_OVERLAP", tuned.get("off_topic_overlap", DEFAULT_OFF_TOPIC_OVERLAP), float
            ),
            embedding_model=model,
            chroma_dir=os.getenv("CHROMA_DIR", "").strip() or "chroma_db",
            upload_dir=os.getenv("UPLOAD_DIR", "").strip() or "uploads",
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "").strip() or "claude-haiku-5-5",
            max_tokens=_read_number("MAX_TOKENS", 1500, int),
            price_input_per_mtok=_read_optional_price("PRICE_INPUT_PER_MTOK"),
            price_output_per_mtok=_read_optional_price("PRICE_OUTPUT_PER_MTOK"),
            thresholds_source=source,
        )
