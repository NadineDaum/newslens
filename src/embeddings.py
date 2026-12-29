"""Create normalized text embeddings for NewsLens."""

from collections.abc import Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"


def load_embedding_model() -> SentenceTransformer:
    """Load the pretrained E5 embedding model.

    Returns:
        A SentenceTransformer instance on MPS or CPU, when available.
    """

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    return SentenceTransformer(
        MODEL_NAME,
        device=device,
    )


def embed_passages(
    model: SentenceTransformer,
    texts: Sequence[str],
) -> np.ndarray:
    """Convert document passages into normalized embedding vectors.

    Args:
        model: Loaded SentenceTransformer model.
        texts: Document passages to encode.

    Returns:
        A NumPy array containing one normalized vector per passage.

    Raises:
        ValueError: If a prefixed passage exceeds the model token limit.
    """

    passages = ["passage: " + text for text in texts]

    # Token validation prevents silent truncation and keeps chunk boundaries explicit.
    for passage in passages:
        tokens = model.tokenizer.encode(
            passage,
            truncation=False,
        )

        if len(tokens) > model.max_seq_length:
            raise ValueError("Passage exceeds model token limit")

    return model.encode(
        passages,
        normalize_embeddings=True,
        show_progress_bar=True,
    )


def embed_query(
    model: SentenceTransformer,
    question: str,
) -> np.ndarray:
    """Convert a search query into a normalized embedding vector.

    Args:
        model: Loaded SentenceTransformer model.
        question: User question to encode.

    Returns:
        A NumPy array containing the normalized query vector.
    """

    return model.encode(
        ["query: " + question],
        normalize_embeddings=True,
    )
