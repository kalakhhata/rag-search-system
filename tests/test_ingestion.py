"""
Unit tests for ingestion/chunker.py and ingestion/parser.py.

Run with:  pytest tests/test_ingestion.py -v
"""

from __future__ import annotations

import pytest

from ingestion.chunker import chunk_text, _split_by_chars
from ingestion.parser import extract_text_from_txt, extract_text


# ── chunker tests ─────────────────────────────────────────────────────────────

class TestChunkText:
    def test_empty_string_returns_empty_list(self) -> None:
        assert chunk_text("", chunk_size=256, overlap=32) == []

    def test_whitespace_only_returns_empty_list(self) -> None:
        assert chunk_text("   \n\t  ", chunk_size=256, overlap=32) == []

    def test_chunks_respect_min_length(self) -> None:
        """Every chunk must be at least 100 characters."""
        text = "This is a fairly long sentence that contains useful information. " * 30
        chunks = chunk_text(text, chunk_size=256, overlap=32)
        for chunk in chunks:
            assert len(chunk) >= 100, f'Chunk too short ({len(chunk)}): ' + repr(chunk)

    def test_chunks_respect_max_length(self) -> None:
        """Every chunk must be at most 600 characters."""
        text = "Word " * 500
        chunks = chunk_text(text, chunk_size=512, overlap=64)
        for chunk in chunks:
            assert len(chunk) <= 600, f'Chunk too long ({len(chunk)}): ' + repr(chunk)

    def test_produces_multiple_chunks_for_long_text(self) -> None:
        text = "The quick brown fox jumps over the lazy dog. " * 50
        chunks = chunk_text(text, chunk_size=200, overlap=30)
        assert len(chunks) > 1

    def test_single_chunk_for_short_text(self) -> None:
        """Text shorter than chunk_size should yield at most one chunk."""
        text = "A" * 150  # 150 chars — above min (100) but below chunk_size
        chunks = chunk_text(text, chunk_size=512, overlap=64)
        assert len(chunks) <= 1

    def test_no_empty_chunks(self) -> None:
        text = "Hello world. " * 100
        chunks = chunk_text(text, chunk_size=300, overlap=50)
        for chunk in chunks:
            assert chunk.strip() != ""

    def test_overlap_preserves_context(self) -> None:
        """Check that some content from chunk N appears in chunk N+1."""
        text = ("The quick brown fox. " * 20) + ("The lazy dog sleeps. " * 20)
        chunks = chunk_text(text, chunk_size=200, overlap=60)
        if len(chunks) < 2:
            pytest.skip("Not enough chunks produced for overlap test")
        # The tail of chunk[0] should share tokens with the head of chunk[1]
        tail = set(chunks[0][-60:].split())
        head = set(chunks[1][:60].split())
        assert tail & head, "No overlap detected between consecutive chunks"

    def test_unicode_text(self) -> None:
        text = "こんにちは世界。これはテストです。" * 40
        chunks = chunk_text(text, chunk_size=200, overlap=30)
        assert isinstance(chunks, list)

    def test_numeric_and_special_chars(self) -> None:
        text = "Value is $1,234.56 (approx. 1.2k). Tax rate: 8.5%. " * 30
        chunks = chunk_text(text, chunk_size=256, overlap=32)
        for chunk in chunks:
            assert len(chunk) >= 100


class TestSplitByChars:
    def test_splits_correctly(self) -> None:
        text = "A" * 300
        chunks = _split_by_chars(text, chunk_size=100, overlap=20)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 100

    def test_overlap_between_chunks(self) -> None:
        text = "ABCDEFGHIJ" * 30  # 300 chars
        chunks = _split_by_chars(text, chunk_size=100, overlap=20)
        if len(chunks) > 1:
            # Last 20 chars of chunk[0] should appear at start of chunk[1]
            assert chunks[0][-20:] == chunks[1][:20]


# ── parser tests ──────────────────────────────────────────────────────────────

class TestParser:
    def test_extract_txt_basic(self) -> None:
        text = "Hello, World! This is a plain text document."
        result = extract_text_from_txt(text.encode("utf-8"))
        assert result == text

    def test_extract_txt_unicode(self) -> None:
        text = "Unicode: 你好世界 — привет мир — مرحبا"
        result = extract_text_from_txt(text.encode("utf-8"))
        assert "Unicode" in result
        assert "你好" in result

    def test_extract_txt_handles_bad_bytes(self) -> None:
        bad_bytes = b"Hello \xff\xfe World"
        result = extract_text_from_txt(bad_bytes)
        assert "Hello" in result
        assert "World" in result

    def test_extract_text_dispatches_txt(self) -> None:
        content = "Plain text file content for testing purposes."
        result = extract_text(content.encode("utf-8"), "document.txt")
        assert result == content

    def test_extract_text_unsupported_extension_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported"):
            extract_text(b"some bytes", "file.docx")

    def test_extract_text_no_extension_raises(self) -> None:
        with pytest.raises(ValueError):
            extract_text(b"data", "noextension")
