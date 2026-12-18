"""Sentence-aware chunking measured in tokens."""
import re
from collections.abc import Callable

SENTENCE_END = re.compile(r"(?<=[.!?।॥])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    parts = SENTENCE_END.split(text)
    return [p.strip() for p in parts if p and p.strip()]


def chunk_text(
    text: str,
    count_tokens: Callable[[str], int],
    max_tokens: int = 200,
    overlap_sentences: int = 1,
) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sent in split_sentences(text):
        n = count_tokens(sent)
        if current and current_tokens + n > max_tokens:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_tokens = sum(count_tokens(s) for s in current)
        current.append(sent)
        current_tokens += n
    if current:
        chunks.append(" ".join(current))
    return chunks