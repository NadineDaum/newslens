"""REST API for the NewsLens RAG application."""

from contextlib import asynccontextmanager
from urllib.error import URLError

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .pipeline import prepare_pipeline, answer_question


# Initialize the pipeline once at server startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and release the RAG pipeline for the API lifecycle."""

    app.state.pipeline = prepare_pipeline()

    yield

    app.state.pipeline = None


app = FastAPI(
    title="NewsLens API",
    description="Local RAG application for German news articles",
    version="0.1.0",
    lifespan=lifespan
)


# Define the expected request structure
class QuestionRequest(BaseModel):

    question: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


# Endpoint 1: Health check
@app.get("/health")
def health(request: Request):
    """Report API readiness and the number of available text chunks."""

    return {
        "status": "pipeline_ready",
        "chunks": len(request.app.state.pipeline["chunks"])
    }


# Endpoint 2: Answer a question
@app.post("/ask")
def ask(body: QuestionRequest, request: Request):
    """Retrieve relevant sources and generate an answer for a question."""

    if not body.question.strip():
        raise HTTPException(
            status_code=422,
            detail="Question must not be empty"
        )

    try:
        return answer_question(
            question=body.question,
            pipeline=request.app.state.pipeline,
            top_k=body.top_k
        )

    except (URLError, TimeoutError):
        raise HTTPException(
            status_code=503,
            detail="Ollama service unavailable"
        )
