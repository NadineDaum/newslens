"""Orchestrate document preparation, retrieval, and answer generation."""

import logging
from time import perf_counter
from typing import Any
from urllib.error import URLError

from .data import load_articles, chunk_articles
from .embeddings import load_embedding_model, embed_passages
from .generation import generate_answer
from .retrieval import retrieve


logger = logging.getLogger("newslens.pipeline")


def prepare_pipeline(n_articles: int = 30) -> dict[str, Any]:
    """Initialize all objects required for a NewsLens RAG request.

    Args:
        n_articles: Number of source articles used to build text chunks.

    Returns:
        A dictionary containing chunks, the embedding model, and embeddings.

    Raises:
        ValueError: If no text passages can be created.
    """

    articles = load_articles(n=n_articles)
    chunks = chunk_articles(articles)

    if chunks.empty:
        raise ValueError("No passages available")

    model = load_embedding_model()

    embeddings = embed_passages(
        model,
        chunks["text"].tolist(),
    )

    return {
        "chunks": chunks,
        "model": model,
        "embeddings": embeddings,
    }


def answer_question(
    question: str,
    pipeline: dict[str, Any],
    top_k: int = 3,
) -> dict[str, Any]:
    """Retrieve sources and generate a source-grounded answer.

    Args:
        question: Research question to answer.
        pipeline: Objects prepared by :func:`prepare_pipeline`.
        top_k: Number of source passages to retrieve.

    Returns:
        The question, generated answer, and serialized source metadata.

    Raises:
        ValueError: If the question is empty or retrieval parameters are invalid.
        URLError: If Ollama is unreachable.
        TimeoutError: If answer generation exceeds its request timeout.
    """

    logger.info("RAG request started | top_k=%s", top_k)

    start_time = perf_counter()

    if not question.strip():
        logger.warning("RAG request rejected | empty question")
        raise ValueError("Question must not be empty")

    sources = retrieve(
        question=question,
        chunks=pipeline["chunks"],
        embeddings=pipeline["embeddings"],
        model=pipeline["model"],
        top_k=top_k,
    )

    try:
        answer = generate_answer(question, sources)

    except (URLError, TimeoutError) as error:
        logger.error(
            "RAG generation failed | error_type=%s",
            type(error).__name__,
        )
        raise

    duration = perf_counter() - start_time
    logger.info(
        "RAG request completed | latency=%.2fs",
        duration,
    )

    return {
        "question": question,
        "answer": answer,
        "sources": sources[
            ["source_id", "similarity"]
        ].to_dict(orient="records"),
    }
