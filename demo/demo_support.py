"""Resource bounds for the public, offline Streamlit demonstration."""
from pathlib import Path

from docqa.retrieval import make_chunks, read_document

MAX_UPLOAD_BYTES = 128 * 1024
MAX_TEXT_CHARS = 60_000
MAX_CHUNKS = 128
MAX_QUESTION_CHARS = 500
SAMPLE_PDF = Path(__file__).resolve().parent / "sample_handbook.pdf"


def sample_pdf_bytes() -> bytes:
    """Only a fixed synthetic repository file is read, never a user path."""
    if SAMPLE_PDF.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError("Bundled sample exceeds demo size limits.")
    return SAMPLE_PDF.read_bytes()


def sample_pages() -> list[str]:
    sample_pdf_bytes()
    return read_document(SAMPLE_PDF)


def text_pages(data: bytes) -> list[str]:
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Text file exceeds the 128 KiB limit.")
    try:
        content = data.decode("utf-8-sig")
    except UnicodeError as exc:
        raise ValueError("Choose a UTF-8 plain-text file.") from exc
    if "\x00" in content:
        raise ValueError("Choose a UTF-8 plain-text file.")
    if len(content) > MAX_TEXT_CHARS:
        raise ValueError("Text exceeds the 60,000 character limit.")
    return [content]


def bounded_chunks(pages: list[str]):
    """Cap document text and index rows before any ML computation."""
    if sum(map(len, pages)) > MAX_TEXT_CHARS:
        raise ValueError("Text exceeds the 60,000 character limit.")
    chunks = make_chunks(pages, chunk_size=200, overlap=30)
    if len(chunks) > MAX_CHUNKS:
        raise ValueError("Document exceeds the 128 chunk limit.")
    return chunks
