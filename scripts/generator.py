from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Tuple

from ollama import Client, ResponseError
from pydantic import BaseModel, ValidationError

from .chunking import Chunk

MODEL = os.getenv("RAG_MODEL", "llama3.1")
# Ollama silently drops whatever doesn't fit in the context window. Thai takes about 4x the
# tokens of English: 8 retrieved Thai pages measured ~8-9k tokens, 20 pages ~22k.
NUM_CTX = int(os.getenv("RAG_NUM_CTX", "32768"))
TEMPERATURE = 0.0
REFUSAL = "Insufficient information in dataset."

SYSTEM_PROMPT = (
    "You are a constrained question-answering system. "
    "You MUST answer using ONLY the numbered context blocks provided. "
    "Do NOT use prior knowledge. "
    "Answer in the same language as the question. "
    "List the numbers of the context blocks your answer is based on in source_ids. "
    "If the answer is not stated in the context, "
    f"set answer to exactly '{REFUSAL}' and leave source_ids empty."
)


class ModelUnavailable(RuntimeError):
    """Ollama is not running, or the model is not installed."""


@lru_cache(maxsize=1)
def get_client() -> Client:
    return Client()  # uses OLLAMA_HOST (default http://127.0.0.1:11434); connects on first request


def ollama_call(method: str, model: str, **kwargs):
    """get_client().<method>(model=model, ...) with Ollama failures turned into ModelUnavailable."""
    try:
        return getattr(get_client(), method)(model=model, **kwargs)
    except ConnectionError:
        raise ModelUnavailable("Ollama is not running. Start the Ollama app (or run: ollama serve).") from None
    except ResponseError as e:
        if e.status_code == 404:
            raise ModelUnavailable(f"Model '{model}' is not installed. Run: ollama pull {model}") from None
        raise ModelUnavailable(f"Ollama error: {e.error}") from None


@dataclass(frozen=True)
class Answer:
    answer: str
    citations: List[str]
    used_chunks: List[str]


class GroundedResponse(BaseModel):
    answer: str
    source_ids: List[int]


def _build_citation(chunk: Chunk) -> str:
    # dataset/file.txt::page_3  →  dataset/file.txt#page_3
    if "::" in chunk.chunk_id:
        return chunk.chunk_id.replace("::", "#")
    return chunk.chunk_id


def _is_refusal(text: str) -> bool:
    cleaned = text.strip().strip("'\"“”‘’").strip().lower()
    return cleaned.startswith(REFUSAL.lower().rstrip("."))


def _ask_model(question: str, chunks: List[str]) -> Optional[GroundedResponse]:
    """Returns None if the model's reply doesn't fit the GroundedResponse schema."""
    context = "\n---\n".join(f"[{i}]\n{text}" for i, text in enumerate(chunks, start=1))

    response = ollama_call(
        "chat",
        MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n<<<\n{context}\n>>>\n\nQuestion:\n{question}"},
        ],
        format=GroundedResponse.model_json_schema(),  # constrains the reply to this JSON shape
        options={"temperature": TEMPERATURE, "num_ctx": NUM_CTX},
    )
    try:
        return GroundedResponse.model_validate_json(response.message.content or "")
    except ValidationError:
        return None


def generate_grounded_answer(
    question: str,
    retrieved: List[Tuple[Chunk, float]],) -> Answer:
    """
    Generate answer with the local Ollama model.
    Grounding decision is delegated to the model; citations are the pages it says it used.
    """
    refusal = Answer(answer=REFUSAL, citations=[], used_chunks=[])
    if not retrieved:
        return refusal

    response = _ask_model(question, [chunk.text for chunk, _ in retrieved])
    if response is None or _is_refusal(response.answer):
        return refusal

    cited_ids = {i for i in response.source_ids if 1 <= i <= len(retrieved)}
    cited = [chunk for i, (chunk, _) in enumerate(retrieved, start=1) if i in cited_ids]
    if not cited:  # an answer that names no page it came from isn't grounded (e.g. prior knowledge)
        return refusal

    citations = []
    used_chunks = []
    for chunk in cited:
        citation = _build_citation(chunk)
        if citation not in citations:
            citations.append(citation)
        if chunk.chunk_id not in used_chunks:
            used_chunks.append(chunk.chunk_id)

    return Answer(
        answer=response.answer.strip(),
        citations=citations,
        used_chunks=used_chunks,
    )
