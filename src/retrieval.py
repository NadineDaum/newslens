
"""Semantic retrieval for NewsLens."""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .embeddings import embed_query


def retrieve(question, chunks, embeddings, model, top_k=3):
    """Return the most similar document passages."""

    # Input validation
    if not 1 <= top_k <= len(chunks):
        raise ValueError("Invalid top_k")

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must match")

    # Convert question into a vector
    query_embedding = embed_query(model, question)

    # Calculate similarity
    scores = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    # Rank passages
    indices = np.argsort(-scores)[:top_k]

    results = chunks.iloc[indices].copy()
    results["similarity"] = scores[indices]

    return results
