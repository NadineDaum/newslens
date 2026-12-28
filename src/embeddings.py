
"""Text embeddings for NewsLens."""

import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"


def load_embedding_model():
    """Load the pretrained embedding model."""

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    return SentenceTransformer(
        MODEL_NAME,
        device=device
    )


def embed_passages(model, texts):
    """Convert document passages into vectors."""

    passages = ["passage: " + text for text in texts]

    # Validate the model's token limit
    for passage in passages:
        tokens = model.tokenizer.encode(
            passage,
            truncation=False
        )

        if len(tokens) > model.max_seq_length:
            raise ValueError("Passage exceeds model token limit")

    return model.encode(
        passages,
        normalize_embeddings=True,
        show_progress_bar=True
    )


def embed_query(model, question):
    """Convert a search query into a vector."""

    return model.encode(
        ["query: " + question],
        normalize_embeddings=True
    )
