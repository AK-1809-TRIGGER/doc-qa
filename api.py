"""Minimal local FastAPI retrieval demo; no LLM or credentials required."""

from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from docqa.answer import ABSTAIN_TEXT
from docqa.retrieval import RetrievalIndex, make_chunks

app = FastAPI(title="DocQA Retrieval API", version="1.0.0")


class SearchRequest(BaseModel):
    document: str = Field(min_length=1, max_length=200_000)
    question: str = Field(min_length=1, max_length=2_000)
    retriever: Literal["tfidf", "lsa"] = "tfidf"
    top_k: int = Field(default=3, ge=1, le=20)
    chunk_size: int = Field(default=200, ge=2, le=1_000)
    overlap: int = Field(default=30, ge=0, le=999)
    min_score: float | None = Field(default=None, ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(request: SearchRequest):
    try:
        index = RetrievalIndex(
            make_chunks([request.document], request.chunk_size, request.overlap),
            request.retriever,
        )
        hits = index.search(request.question, request.top_k, request.min_score)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "retriever": index.method,
        "chunks": len(index.chunks),
        "status": "evidence" if hits else "no_evidence",
        "message": "Retrieved excerpts, not an answer." if hits else ABSTAIN_TEXT,
        "hits": [asdict(hit) for hit in hits],
    }
