import pandas as pd
import pytest

from src.data import chunk_articles


def test_chunk_count():
    articles = pd.DataFrame({
        "text": ["eins zwei drei vier fünf sechs sieben"]
    })

    chunks = chunk_articles(
        articles,
        chunk_size=4,
        overlap=1
    )

    assert len(chunks) == 2


def test_chunk_overlap():
    articles = pd.DataFrame({
        "text": ["eins zwei drei vier fünf sechs sieben"]
    })

    chunks = chunk_articles(
        articles,
        chunk_size=4,
        overlap=1
    )

    assert chunks.iloc[0]["text"] == "eins zwei drei vier"
    assert chunks.iloc[1]["text"] == "vier fünf sechs sieben"


def test_invalid_overlap():
    articles = pd.DataFrame({
        "text": ["Ein kurzer Beispieltext"]
    })

    with pytest.raises(ValueError):
        chunk_articles(
            articles,
            chunk_size=4,
            overlap=5
        )