"""Offline sparse and dense retrieval, with stable document citations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_PAGES = 200
MAX_TEXT_CHARS = 2_000_000
MAX_QUESTION_CHARS = 2_000


@dataclass(frozen=True)
class Chunk:
    citation: str
    text: str


@dataclass(frozen=True)
class Hit:
    citation: str
    text: str
    score: float


def read_document(path: str | Path) -> list[str]:
    """Read UTF-8 .txt or PDF; preserve page boundaries for source citations."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError("File not found or not a regular file.")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("File exceeds the 20 MiB limit.")
    suffix = path.suffix.lower()
    try:
        if suffix == ".txt":
            pages = [path.read_text(encoding="utf-8")]
        elif suffix == ".pdf":
            with path.open("rb") as handle:
                reader = PdfReader(handle)
                if reader.is_encrypted:
                    raise ValueError("Encrypted PDFs are not supported.")
                if len(reader.pages) > MAX_PAGES:
                    raise ValueError("PDF exceeds the 200-page limit.")
                pages = []
                total = 0
                for page in reader.pages:
                    text = page.extract_text() or ""
                    total += len(text)
                    if total > MAX_TEXT_CHARS:
                        raise ValueError("Extracted text exceeds the character limit.")
                    pages.append(text)
        else:
            raise ValueError("Only .pdf and .txt files are supported.")
    except (OSError, UnicodeError) as exc:
        raise ValueError("Could not read the file as UTF-8 text or PDF.") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not parse the PDF.") from exc
    return pages


def make_chunks(
    pages: list[str], chunk_size: int = 200, overlap: int = 30
) -> list[Chunk]:
    """Use overlapping word windows, keeping PDF page numbers intact."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")
    if len(pages) > MAX_PAGES or sum(map(len, pages)) > MAX_TEXT_CHARS:
        raise ValueError("Document exceeds the page or text-size limit.")
    chunks = []
    for page_num, text in enumerate(pages, 1):
        words = text.split()
        step = chunk_size - overlap
        for chunk_num, start in enumerate(range(0, len(words), step), 1):
            chunks.append(
                Chunk(
                    f"p{page_num}:c{chunk_num}",
                    " ".join(words[start : start + chunk_size]),
                )
            )
            if start + chunk_size >= len(words):
                break
    if not chunks:
        raise ValueError("No extractable text found; image-only PDFs require OCR.")
    return chunks


class RetrievalIndex:
    """TF-IDF by default; optional local dense LSA vectors via truncated SVD.

    LSA learns a low-rank term/document representation from this document,
    not a pretrained language-model embedding. It is intentionally offline.
    """

    def __init__(self, chunks: list[Chunk], method: str = "tfidf"):
        if method not in {"tfidf", "lsa"}:
            raise ValueError("Retriever must be 'tfidf' or 'lsa'.")
        self.chunks = list(chunks)
        if not self.chunks:
            raise ValueError("Cannot index an empty document.")
        self.method = method
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        try:
            self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])
        except ValueError as exc:
            raise ValueError("Document contains no indexable words.") from exc
        self.svd = None
        self.vectors = None
        if method == "lsa":
            components = min(64, self.matrix.shape[0], self.matrix.shape[1] - 1)
            if components < 2:
                raise ValueError("LSA needs at least 2 chunks and enough unique terms.")
            self.svd = TruncatedSVD(n_components=components, random_state=42)
            self.vectors = normalize(self.svd.fit_transform(self.matrix))

    def search(self, question: str, top_k: int = 3, min_score: float | None = None) -> list[Hit]:
        if not question.strip() or len(question) > MAX_QUESTION_CHARS:
            raise ValueError("Question must contain 1–2000 characters.")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")
        threshold = min_score if min_score is not None else (0.08 if self.method == "tfidf" else 0.35)
        if not 0 <= threshold <= 1:
            raise ValueError("min_score must be between 0 and 1.")
        query = self.vectorizer.transform([question])
        if query.nnz == 0:
            return []  # Never return arbitrary contexts for all-OOV/stopword queries.
        if self.svd is None:
            scores = cosine_similarity(query, self.matrix).ravel()
        else:
            vector = normalize(self.svd.transform(query))
            if not np.any(vector):
                return []
            scores = cosine_similarity(vector, self.vectors).ravel()
        order = np.argsort(-scores, kind="stable")
        hits = []
        for idx in order:
            score = float(scores[idx])
            if score <= 0 or score < threshold:
                continue
            chunk = self.chunks[idx]
            hits.append(Hit(chunk.citation, chunk.text, round(score, 6)))
            if len(hits) == top_k:
                break
        return hits
