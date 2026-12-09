"""Small fake helpers so the tests run fast, offline and without an API key.

IMPORTANT: WordCountEmbedder is NOT a real embedding model. It only counts shared
words, which is enough to test our own code (chunking, storing, searching,
thresholds, citations). The real model is tested in test_embeddings.py.
"""

import math
import re

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "of", "to", "in", "on", "for", "and", "or", "do", "does",
    "how", "many", "what", "who", "which", "get", "per", "at", "by", "be", "it", "its", "with", "can",
}


class WordCountEmbedder:
    """Gives every distinct word its own position in the vector (bag of words), then normalises.

    The word -> position table is shared by all instances so that texts embedded at
    different times (indexing vs. asking) use the same positions.
    """

    dimension = 4096
    _positions = {}  # shared word -> position table

    def embed(self, texts):
        return [self._embed_one(text) for text in texts]

    def _position(self, word):
        if word not in self._positions:
            if len(self._positions) >= self.dimension:
                raise RuntimeError("Fake vocabulary is full; raise 'dimension'.")
            self._positions[word] = len(self._positions)
        return self._positions[word]

    def _embed_one(self, text):
        vector = [0.0] * self.dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word not in STOP_WORDS:
                vector[self._position(word)] += 1.0
        length = math.sqrt(sum(value * value for value in vector))
        return [value / length for value in vector] if length else vector


class RecordingGenerator:
    """Pretends to be an answer generator: records calls and returns a fixed text."""

    mode = "fake"

    def __init__(self, answer="A fake answer.", input_tokens=None, output_tokens=None, is_mock=False):
        self.answer = answer
        self.input_tokens, self.output_tokens, self.is_mock = input_tokens, output_tokens, is_mock
        self.calls = []

    def generate(self, question, chunks):
        from src.answer_generator import GenerationResult

        self.calls.append((question, chunks))
        return GenerationResult(
            text=self.answer, model="fake-model", is_mock=self.is_mock,
            input_tokens=self.input_tokens, output_tokens=self.output_tokens,
        )


class CitingGenerator(RecordingGenerator):
    """Answers with `key` and cites the first passage that really contains it (or says not-found)."""

    def __init__(self, key, **kwargs):
        super().__init__(**kwargs)
        self.key = key

    def generate(self, question, chunks):
        for number, chunk in enumerate(chunks, start=1):
            if self.key in chunk.text:
                self.answer = f"The value is {self.key} [{number}]."
                return super().generate(question, chunks)
        self.answer = "The answer is not available in the provided documents."
        return super().generate(question, chunks)
