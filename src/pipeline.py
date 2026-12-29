"""Orchestration of the NewsLens RAG pipeline."""

from .data import load_articles, chunk_articles
from .embeddings import load_embedding_model, embed_passages
from .retrieval import retrieve
from .generation import generate_answer
import logging
from time import perf_counter
from urllib.error import URLError


logger = logging.getLogger("newslens.pipeline")

def prepare_pipeline(n_articles=30):
    """Initialize the RAG pipeline."""

    articles = load_articles(n=n_articles)
    chunks = chunk_articles(articles)

    if chunks.empty:
        raise ValueError("No passages available")

    model = load_embedding_model()

    embeddings = embed_passages(
        model,
        chunks["text"].tolist()
    )

    return {
        "chunks": chunks,
        "model": model,
        "embeddings": embeddings
    }


def answer_question(question, pipeline, top_k=3):
    """Retrieve sources and generate an answer."""
    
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
        top_k=top_k
    )

    try:
        answer = generate_answer(question, sources)

    except (URLError, TimeoutError) as error:
        logger.error(
            "RAG generation failed | error_type=%s",
            type(error).__name__
        )
        raise

    duration = perf_counter() - start_time
    logger.info(
        "RAG request completed | latency=%.2fs",
        duration
    )

    return {
        "question": question,
        "answer": answer,
        "sources": sources[
            ["source_id", "similarity"]
        ].to_dict(orient="records")
    }
