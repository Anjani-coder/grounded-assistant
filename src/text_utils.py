"""Small text helpers shared by the guardrails and the scope check."""

import re
import unicodedata

# Words that carry no topic information. Used to find a question's "content words".
STOP_WORDS = {
    "a", "about", "above", "after", "all", "also", "am", "an", "and", "any", "are", "as", "at", "be",
    "because", "been", "before", "being", "between", "but", "by", "can", "could", "did", "do", "does",
    "doing", "done", "for", "from", "get", "gets", "give", "had", "has", "have", "having", "he", "her",
    "here", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "know", "let", "like",
    "many", "may", "me", "might", "much", "must", "my", "need", "no", "not", "of", "on", "one", "or",
    "other", "our", "out", "over", "per", "please", "she", "should", "so", "some", "such", "tell", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to", "too", "under",
    "up", "us", "very", "want", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "whose", "why", "will", "with", "would", "yes", "you", "your", "yours", "today", "now",
}


def normalize_text(text: str) -> str:
    """Lower-case, remove invisible characters, fold look-alike characters, squeeze spaces.

    This makes simple tricks like "IGNORE   previous" or zero-width characters inside a
    word harmless. (It does NOT defend against every trick; see the README limitations.)
    """
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff]", "", text)  # zero-width characters
    text = text.casefold()
    return re.sub(r"\s+", " ", text).strip()


def stem(word: str) -> str:
    """Very light stemming so 'days' and 'day' (or 'employees' and 'employee') compare equal."""
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 4 and word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def content_words(text: str) -> set[str]:
    """The set of meaningful (stemmed) words in a text: no stop words, no tiny words."""
    words = re.findall(r"[a-z0-9]+", normalize_text(text))
    return {stem(word) for word in words if len(word) >= 3 and word not in STOP_WORDS}


def build_vocabulary(texts: list[str]) -> set[str]:
    """All content words that appear in the indexed documents."""
    vocabulary: set[str] = set()
    for text in texts:
        vocabulary |= content_words(text)
    return vocabulary


def vocabulary_overlap(question: str, vocabulary: set[str]) -> float:
    """Share (0 to 1) of the question's content words that occur in the documents."""
    words = content_words(question)
    if not words:
        return 0.0
    return len(words & vocabulary) / len(words)
