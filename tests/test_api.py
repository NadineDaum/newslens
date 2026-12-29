from types import SimpleNamespace
from urllib.error import URLError

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from src.api import QuestionRequest, ask
import src.api as api_module


def test_api_rejects_empty_question_body():
    body = QuestionRequest(question="   ", top_k=3)
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(pipeline={})
        )
    )

    with pytest.raises(HTTPException) as error:
        ask(body, request)

    assert error.value.status_code == 422


def test_api_validates_top_k_lower_bound():
    with pytest.raises(ValidationError):
        QuestionRequest(question="Test question", top_k=0)


def test_api_validates_top_k_upper_bound():
    with pytest.raises(ValidationError):
        QuestionRequest(question="Test question", top_k=11)


def test_api_returns_http_503_for_ollama_failure(monkeypatch):
    body = QuestionRequest(question="Test question", top_k=3)
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(pipeline={})
        )
    )

    def unavailable(**kwargs):
        raise URLError("Ollama unavailable")

    monkeypatch.setattr(api_module, "answer_question", unavailable)

    with pytest.raises(HTTPException) as error:
        ask(body, request)

    assert error.value.status_code == 503
