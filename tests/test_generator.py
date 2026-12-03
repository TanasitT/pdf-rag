import re
from types import SimpleNamespace

import pytest
from ollama import ResponseError

from scripts import generator
from scripts.chunking import Chunk
from scripts.generator import REFUSAL, GroundedResponse, ModelUnavailable, generate_grounded_answer

RETRIEVED = [
    (Chunk("dataset/a.pdf", f"dataset/a.pdf::page_{i}", f"text {i}", i), 1.0 / i)
    for i in (1, 2, 3)
]


def fake_model(monkeypatch, response):
    monkeypatch.setattr(generator, "_ask_model", lambda question, chunks: response)


def fake_client(monkeypatch, reply=None, error=None):
    """Replaces the Ollama client; returns the list of chat() calls it receives."""
    calls = []

    class Client:
        def chat(self, **kwargs):
            calls.append(kwargs)
            if error:
                raise error
            return SimpleNamespace(message=SimpleNamespace(content=reply))

    monkeypatch.setattr(generator, "get_client", lambda: Client())
    return calls


def test_client_is_created_without_contacting_ollama(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")  # nothing listens here
    generator.get_client.cache_clear()
    try:
        generator.get_client()
    finally:
        generator.get_client.cache_clear()


def test_request_uses_schema_and_settings(monkeypatch):
    calls = fake_client(monkeypatch, reply='{"answer": "An answer.", "source_ids": [1]}')
    assert generator._ask_model("q", ["page one"]) == GroundedResponse(answer="An answer.", source_ids=[1])
    (call,) = calls
    assert call["model"] == generator.MODEL
    assert call["format"] == GroundedResponse.model_json_schema()
    assert call["options"] == {"temperature": 0.0, "num_ctx": generator.NUM_CTX}
    assert "[1]\npage one" in call["messages"][1]["content"]


def test_reply_that_breaks_the_schema_is_a_refusal(monkeypatch):
    fake_client(monkeypatch, reply="Sure! The answer is 42.")
    assert generate_grounded_answer("q", RETRIEVED).answer == REFUSAL


def test_ollama_not_running(monkeypatch):
    fake_client(monkeypatch, error=ConnectionError("Failed to connect to Ollama."))
    with pytest.raises(ModelUnavailable, match="not running"):
        generate_grounded_answer("q", RETRIEVED)


def test_model_not_installed(monkeypatch):
    fake_client(monkeypatch, error=ResponseError(f"model '{generator.MODEL}' not found", 404))
    with pytest.raises(ModelUnavailable, match=re.escape(f"ollama pull {generator.MODEL}")):
        generate_grounded_answer("q", RETRIEVED)


def test_only_cited_pages_are_returned(monkeypatch):
    fake_model(monkeypatch, GroundedResponse(answer="An answer.", source_ids=[2, 2, 9, 0]))
    ans = generate_grounded_answer("q", RETRIEVED)
    assert ans.citations == ["dataset/a.pdf#page_2"]
    assert ans.used_chunks == ["dataset/a.pdf::page_2"]


@pytest.mark.parametrize("source_ids", [[], [0, 9]])
def test_answer_without_valid_sources_is_a_refusal(monkeypatch, source_ids):
    fake_model(monkeypatch, GroundedResponse(answer="France", source_ids=source_ids))
    ans = generate_grounded_answer("q", RETRIEVED)
    assert ans.answer == REFUSAL and ans.citations == [] and ans.used_chunks == []


@pytest.mark.parametrize("text", [
    REFUSAL,
    "'Insufficient information in dataset.'",
    "insufficient information in dataset",
    "  Insufficient information in dataset.  \n",
])
def test_refusal_variants(monkeypatch, text):
    fake_model(monkeypatch, GroundedResponse(answer=text, source_ids=[1]))
    ans = generate_grounded_answer("q", RETRIEVED)
    assert ans.answer == REFUSAL and ans.citations == [] and ans.used_chunks == []


def test_model_declines(monkeypatch):
    fake_model(monkeypatch, None)
    assert generate_grounded_answer("q", RETRIEVED).answer == REFUSAL


def test_nothing_retrieved_skips_the_model(monkeypatch):
    def fail(*args):
        raise AssertionError("model should not be called")

    monkeypatch.setattr(generator, "_ask_model", fail)
    assert generate_grounded_answer("q", []).answer == REFUSAL
