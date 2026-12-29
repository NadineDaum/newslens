import io
import json

import pandas as pd

import src.generation as generation_module
from src.generation import build_prompt


def test_prompt_contains_question():

    question = "Was ist Arbeitslosigkeit?"
    prompt = build_prompt(question)

    assert question in prompt


def test_prompt_contains_sources():

    sources = pd.DataFrame({
        "source_id": ["A1"],
        "text": ["Ein künstlicher Beispieltext."]
    })

    prompt = build_prompt("Testfrage", sources)

    assert "[A1]" in prompt
    assert "Ein künstlicher Beispieltext." in prompt


def test_prompt_without_sources():

    prompt = build_prompt("Testfrage")

    assert "No documents provided." in prompt


def test_generate_answer_with_mocked_ollama(monkeypatch):
    response_body = json.dumps({
        "message": {
            "content": "Mocked answer"
        }
    }).encode()

    class MockResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self.close()

    def mock_urlopen(request, timeout):
        assert timeout == 180
        assert request.full_url == generation_module.URL
        return MockResponse(response_body)

    monkeypatch.setattr(generation_module, "urlopen", mock_urlopen)

    answer = generation_module.generate_answer("Test question")

    assert answer == "Mocked answer"
