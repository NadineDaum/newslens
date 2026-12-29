"""Expose the NewsLens RAG pipeline through a FastAPI REST service."""

from contextlib import asynccontextmanager
from typing import Any
from urllib.error import URLError

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .pipeline import answer_question, prepare_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the RAG pipeline once for the API application lifecycle.

    Args:
        app: FastAPI application receiving the prepared pipeline state.

    Yields:
        Control to the running application lifecycle.
    """

    app.state.pipeline = prepare_pipeline()

    yield

    app.state.pipeline = None


app = FastAPI(
    title="NewsLens API",
    description="Local RAG application for German news articles",
    version="0.1.0",
    lifespan=lifespan,
)


class QuestionRequest(BaseModel):
    """Request body for source-grounded answer generation."""

    question: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    """Report API readiness and the number of available text chunks.

    Args:
        request: FastAPI request containing application state.

    Returns:
        A status dictionary with the prepared chunk count.
    """

    return {
        "status": "pipeline_ready",
        "chunks": len(request.app.state.pipeline["chunks"]),
    }


@app.post("/ask")
def ask(body: QuestionRequest, request: Request) -> dict[str, Any]:
    """Retrieve relevant sources and generate an answer for a question.

    Args:
        body: Validated question request.
        request: FastAPI request containing the prepared pipeline.

    Returns:
        The question, answer, and serialized source metadata.

    Raises:
        HTTPException: If the question is empty or Ollama is unavailable.
    """

    if not body.question.strip():
        raise HTTPException(
            status_code=422,
            detail="Question must not be empty",
        )

    try:
        return answer_question(
            question=body.question,
            pipeline=request.app.state.pipeline,
            top_k=body.top_k,
        )

    except (URLError, TimeoutError):
        raise HTTPException(
            status_code=503,
            detail="Ollama service unavailable",
        )
