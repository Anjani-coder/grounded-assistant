"""Strict citation validation.

The model is asked to cite passages like [1], [2]. A marker alone proves nothing, so we check:
  1. the answer contains at least one citation marker,
  2. every marker points to a passage that was ACTUALLY sent to the model (1..N),
  3. every number written in the answer also appears in the passages the answer cites.
If any check fails, the answer is not shown (see assistant.py).
"""

import re
from dataclasses import dataclass, field

CITATION_RE = re.compile(r"\[(\d{1,3})\]")
NUMBER_RE = re.compile(r"\d+(?:[.,:]\d+)*")


@dataclass
class CitationCheck:
    valid: bool
    cited: list[int] = field(default_factory=list)      # sorted, unique, 1-based
    problems: list[str] = field(default_factory=list)


def extract_citations(answer: str) -> list[int]:
    """Return the sorted unique citation numbers found in the answer."""
    return sorted({int(number) for number in CITATION_RE.findall(answer)})


def validate_citations(answer: str, passages: list) -> CitationCheck:
    """Check an answer against the passages that were given to the model (RetrievedChunk objects)."""
    cited = extract_citations(answer)
    problems = []

    if not cited:
        return CitationCheck(False, [], ["The answer contains no citation like [1]."])

    out_of_range = [n for n in cited if not 1 <= n <= len(passages)]
    if out_of_range:
        problems.append(
            f"Citation(s) {out_of_range} do not refer to a retrieved passage (only 1..{len(passages)} exist)."
        )
        return CitationCheck(False, cited, problems)

    cited_text = " ".join(passages[n - 1].text for n in cited)
    answer_without_markers = CITATION_RE.sub(" ", answer)
    for number in NUMBER_RE.findall(answer_without_markers):
        # the number must appear as a whole token in a cited passage
        if not re.search(rf"(?<![\d.,:]){re.escape(number)}(?!\d)", cited_text):
            problems.append(f"The number '{number}' in the answer does not appear in the cited passage(s).")

    return CitationCheck(not problems, cited, problems)
