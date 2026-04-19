"""
Document text extraction.
Supports PDF (via PyMuPDF) and plain text files.
"""

from __future__ import annotations

import logging

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract all text from a PDF byte stream using PyMuPDF."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    pages: list[str] = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        pages.append(page.get_text())
    doc.close()
    return "\n".join(pages)


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Decode plain text bytes as UTF-8 (replacing errors)."""
    return file_bytes.decode("utf-8", errors="replace")


def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Auto-detect file type from the filename extension and extract text.

    Args:
        file_bytes: Raw bytes of the uploaded file.
        filename:   Original filename (used to detect extension).

    Returns:
        Extracted text as a string.

    Raises:
        ValueError: If the file extension is not supported.
    """
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "pdf":
        logger.info(f"Extracting text from PDF: {filename}")
        return extract_text_from_pdf(file_bytes)
    elif ext == "txt":
        logger.info(f"Extracting text from TXT: {filename}")
        return extract_text_from_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file extension: '.{ext}'")
