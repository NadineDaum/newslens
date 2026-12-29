"""Perform cosine-similarity retrieval over embedded document passages."""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .embeddings import embed_query


def retrieve(
    question: str,
    chunks: pd.DataFrame,
    embeddings: np.ndarray,
    model: SentenceTransformer,
    top_k: int = 3,
) -> pd.DataFrame:
    """Return the passages that are most similar to a question.

    Args:
        question: Search query in natural language.
        chunks: DataFrame of document passages and source identifiers.
        embeddings: Passage embeddings aligned with the DataFrame row order.
        model: SentenceTransformer used to embed the query.
        top_k: Number of passages to retrieve.

    Returns:
        The selected chunk rows with a ``similarity`` column.

    Raises:
        ValueError: If ``top_k`` or the chunk/embedding dimensions are invalid.
    """

    # Validate against the corpus size rather than assuming a fixed retrieval count.
    if not 1 <= top_k <= len(chunks):
        raise ValueError("Invalid top_k")

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must match")

    query_embedding = embed_query(model, question)

    scores = cosine_similarity(
        query_embedding,
        embeddings,
    )[0]

    indices = np.argsort(-scores)[:top_k]

    results = chunks.iloc[indices].copy()
    results["similarity"] = scores[indices]

    return results
