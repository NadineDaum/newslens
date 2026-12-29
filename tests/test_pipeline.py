from types import SimpleNamespace
from urllib.error import URLError

import numpy as np
import pandas as pd
import pytest

import src.pipeline as pipeline_module


def test_answer_question_rejects_empty_question():
    with pytest.raises(ValueError, match="Question must not be empty"):
        pipeline_module.answer_question("   ", {})


def test_answer_question_propagates_ollama_connection_error(monkeypatch):
    chunks = pd.DataFrame({
        "source_id": ["A1"],
        "text": ["Test passage"],
    })
    embeddings = np.array([[1.0, 0.0]])

    pipeline = {
        "chunks": chunks,
        "embeddings": embeddings,
        "model": object(),
    }

    monkeypatch.setattr(
        pipeline_module,
        "retrieve",
        lambda **kwargs: chunks,
    )

    def unavailable(*args, **kwargs):
        raise URLError("Ollama unavailable")

    monkeypatch.setattr(
        pipeline_module,
        "generate_answer",
        unavailable,
    )

    with pytest.raises(URLError):
        pipeline_module.answer_question(
            "Test question",
            pipeline,
        )


def test_missing_sources_use_no_documents_prompt(monkeypatch):
    from src.generation import build_prompt

    prompt = build_prompt("Test question", sources=None)

    assert "No documents provided." in prompt
