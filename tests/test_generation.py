
import pandas as pd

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

    assert "Keine Dokumente bereitgestellt." in prompt
