"""Bounded stateless FastAPI retrieval API. Generation remains local CLI-only."""

from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from docqa.answer import ABSTAIN_TEXT
from docqa.api_security import APISettings, QueryGuard, MAX_DOCUMENT_CHARS, MAX_INDEX_CHUNKS
from docqa.retrieval import RetrievalIndex, make_chunks


class SearchRequest(BaseModel):
    document: str = Field(min_length=1, max_length=MAX_DOCUMENT_CHARS)
    question: str = Field(min_length=1, max_length=2_000)
    retriever: Literal["tfidf", "lsa"] = "tfidf"
    top_k: int = Field(default=3, ge=1, le=20)
    chunk_size: int = Field(default=200, ge=2, le=1_000)
    overlap: int = Field(default=30, ge=0, le=999)
    min_score: float | None = Field(default=None, ge=0, le=1)


def create_app(settings: APISettings | None = None) -> FastAPI:
    settings = settings or APISettings.from_environment()
    local = settings.mode == "loopback"
    application = FastAPI(
        title="DocQA Retrieval API",
        version="1.1.0",
        docs_url="/docs" if local else None,
        redoc_url="/redoc" if local else None,
        openapi_url="/openapi.json" if local else None,
    )
    application.add_middleware(QueryGuard, settings=settings)

    @application.exception_handler(RequestValidationError)
    async def redacted_validation_error(request, exc):
        # FastAPI's default validation output can contain the actual input text.
        return JSONResponse({"detail": "Invalid request parameters."}, status_code=422)

    @application.get("/health")
    def health():
        return {"status": "ok"}

    @application.post("/query")
    def query(request: SearchRequest):
        if request.overlap >= request.chunk_size:
            raise HTTPException(status_code=422, detail="Require chunk_size > overlap.")
        # Check the number of windows before tokenization/model fitting, rather
        # than allowing a tiny stride to create thousands of chunks.
        word_count = len(request.document.split())
        extra_words = max(0, word_count - request.chunk_size)
        stride = request.chunk_size - request.overlap
        expected_chunks = 1 + (extra_words + stride - 1) // stride
        if expected_chunks > MAX_INDEX_CHUNKS:
            raise HTTPException(status_code=422, detail="Request exceeds the 128-chunk index limit.")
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

    return application


app = create_app()
