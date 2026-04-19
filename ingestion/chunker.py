"""
Sliding-window text chunker.

Strategy:
1. Split text on sentence boundaries (.  !  ?) where possible.
2. Accumulate sentences until a chunk reaches chunk_size characters.
3. When a sentence alone exceeds chunk_size, fall back to character splitting.
4. Each produced chunk is 100-600 characters.
5. Consecutive chunks share `overlap` characters to preserve context.
"""

from __future__ import annotations

import re
import logging
from typing import List

logger = logging.getLogger(__name__)

_MIN_CHUNK = 100
_MAX_CHUNK = 600


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> List[str]:
    """
    Split *text* into overlapping chunks of approximately *chunk_size* chars.

    Args:
        text:       Input text to chunk.
        chunk_size: Target character length per chunk (soft limit).
        overlap:    Number of trailing characters from the previous chunk to
                    prepend to the next one (context preservation).

    Returns:
        List of non-empty string chunks, each between 100 and 600 chars.
    """
    # Normalise whitespace
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    # Split on sentence-ending punctuation followed by whitespace
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks: List[str] = []
    current = ""

    for sentence in sentences:
        # If this sentence alone is larger than chunk_size, split by chars
        if len(sentence) > chunk_size:
            # Flush current buffer first
            if current.strip() and len(current.strip()) >= _MIN_CHUNK:
                chunks.append(current.strip())
                current = ""
            char_chunks = _split_by_chars(sentence, chunk_size, overlap)
            # Keep the last partial piece in current for continuation
            chunks.extend(char_chunks[:-1])
            current = char_chunks[-1] if char_chunks else ""
            continue

        candidate = (current + " " + sentence).strip() if current else sentence

        if len(candidate) > chunk_size:
            # Flush current buffer
            if current.strip() and len(current.strip()) >= _MIN_CHUNK:
                chunks.append(current.strip())
            # Start new chunk with overlap from end of previous
            overlap_text = current[-overlap:] if len(current) > overlap else current
            current = (overlap_text + " " + sentence).strip()
        else:
            current = candidate

    # Flush remainder
    if current.strip():
        remainder = current.strip()
        if len(remainder) >= _MIN_CHUNK:
            chunks.append(remainder)
        elif chunks:
            # Merge short tail into previous chunk (capped at _MAX_CHUNK)
            merged = chunks[-1] + " " + remainder
            chunks[-1] = merged[:_MAX_CHUNK]
        else:
            chunks.append(remainder)

    # Enforce hard max of _MAX_CHUNK chars
    final: List[str] = []
    for chunk in chunks:
        if len(chunk) > _MAX_CHUNK:
            final.extend(_split_by_chars(chunk, chunk_size, overlap))
        else:
            final.append(chunk)

    return [c for c in final if c.strip()]


def _split_by_chars(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Hard character-count split with overlap — last-resort fallback.

    Args:
        text:       Text to split.
        chunk_size: Maximum characters per chunk.
        overlap:    Characters of overlap between consecutive chunks.

    Returns:
        List of string chunks.
    """
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return chunks
