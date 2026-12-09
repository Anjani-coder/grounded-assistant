"""Step 2: split page text into small overlapping chunks.

Why chunk? An embedding model and an LLM work best with short, focused text.
A whole document would blur many topics into one vector, so search would be
imprecise, and sending everything to the LLM would be slow, costly and noisy.
Small chunks let us retrieve ONLY the few passages that answer the question.

Why overlap? A sentence at the edge of one chunk might lose its context.
Repeating the last few characters in the next chunk keeps that context.
"""

from dataclasses import dataclass

from src.document_loader import PageText


@dataclass
class Chunk:
    text: str
    source: str        # document name (copied from the original file)
    page: int | None   # page number if the document has pages
    chunk_index: int   # position of this chunk within its page

    @property
    def chunk_id(self) -> str:
        """Unique id used in the vector database."""
        return f"{self.source}|p{self.page or 0}|c{self.chunk_index}"


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into pieces of about chunk_size characters, with overlap."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be 0 or more and smaller than chunk_size.")

    text = " ".join(text.split())  # collapse line breaks and repeated spaces
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            end = _find_nice_break(text, start, end, overlap, chunk_size)
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # step back by 'overlap' (always move forward)
        # Avoid starting in the middle of a word.
        if text[start - 1] != " ":
            next_space = text.find(" ", start, end)
            if next_space != -1:
                start = next_space + 1
    return pieces


def _find_nice_break(text: str, start: int, end: int, overlap: int, chunk_size: int) -> int:
    """Try to end a chunk at a sentence end, otherwise at a space (not mid-word)."""
    # Only look near the end of the window so chunks stay close to chunk_size.
    earliest = min(end, start + max(overlap + 1, int(chunk_size * 0.7)))
    sentence_end = max(text.rfind(mark, earliest, end) for mark in (". ", "? ", "! "))
    if sentence_end != -1:
        return sentence_end + 1  # keep the punctuation mark
    space = text.rfind(" ", earliest, end)
    return space if space != -1 else end


def chunk_pages(pages: list[PageText], chunk_size: int, overlap: int) -> list[Chunk]:
    """Chunk every page, keeping the document name and page number on each chunk."""
    chunks = []
    for page in pages:
        for index, piece in enumerate(split_text(page.text, chunk_size, overlap)):
            chunks.append(Chunk(text=piece, source=page.source, page=page.page, chunk_index=index))
    return chunks
