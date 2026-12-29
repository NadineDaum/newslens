import numpy as np
import pandas as pd
import pytest

from src.retrieval import retrieve


def test_retrieval_ranking(monkeypatch):

    chunks = pd.DataFrame({
        "source_id": ["A", "B", "C"],
        "text": ["Text A", "Text B", "Text C"]
    })

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.8, 0.2]
    ])

    # Replace the real query embedding function
    monkeypatch.setattr(
        "src.retrieval.embed_query",
        lambda model, question: np.array([[1.0, 0.0]])
    )

    results = retrieve(
        question="Test question",
        chunks=chunks,
        embeddings=embeddings,
        model=None,
        top_k=2
    )

    assert results["source_id"].tolist() == ["A", "C"]


def test_invalid_top_k():

    chunks = pd.DataFrame({
        "source_id": ["A"],
        "text": ["Text A"]
    })

    embeddings = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError):
        retrieve(
            question="Test question",
            chunks=chunks,
            embeddings=embeddings,
            model=None,
            top_k=5
        )


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k_bounds(top_k):

    chunks = pd.DataFrame({
        "source_id": ["A"],
        "text": ["Text A"]
    })

    embeddings = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError):
        retrieve(
            question="Test question",
            chunks=chunks,
            embeddings=embeddings,
            model=None,
            top_k=top_k
        )


def test_chunks_and_embeddings_must_match():

    chunks = pd.DataFrame({
        "source_id": ["A", "B"],
        "text": ["Text A", "Text B"]
    })

    embeddings = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError, match="Chunks and embeddings must match"):
        retrieve(
            question="Test question",
            chunks=chunks,
            embeddings=embeddings,
            model=None,
            top_k=1
        )
