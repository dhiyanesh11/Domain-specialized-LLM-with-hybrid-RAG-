"""Generate candidate QA pairs from train chunks using an OpenAI-compatible model."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from domain_rag.finetune.raft import QARecord
from domain_rag.ingest.pipeline import Chunk


def validate_generated_qa(payload: list[dict[str, Any]], allowed_chunk_ids: set[str]) -> list[QARecord]:
    """Accept only questions whose complete gold citation set belongs to the supplied train chunks."""
    records = []
    for i, row in enumerate(payload):
        if not isinstance(row, dict):
            raise TypeError(f"Generated QA row {i} must be a JSON object")
        question = row.get("question")
        answer = row.get("answer")
        ids = row.get("gold_chunk_ids", [])
        if (not isinstance(question, str) or not question.strip()
                or not isinstance(answer, str) or not answer.strip()
                or not isinstance(ids, list) or not ids
                or not all(isinstance(chunk_id, str) and chunk_id.strip() for chunk_id in ids)):
            raise ValueError(f"Generated QA row {i} is missing a question, answer, or gold chunks")
        missing = set(ids) - allowed_chunk_ids
        if missing:
            raise ValueError(f"Generated QA row {i} cites non-train chunks: {sorted(missing)}")
        records.append(QARecord(question.strip(), answer.strip(), list(dict.fromkeys(ids))))
    return records


def generate_qa_pairs(
    train_chunks: list[Chunk], model: str, questions_per_chunk: int = 2, chunks_per_request: int = 4,
    api_key: str | None = None, base_url: str | None = None,
    completion: Callable[[list[dict[str, str]]], str] | None = None,
) -> list[QARecord]:
    """Ask a stronger model for evidence-grounded QA using only the supplied train chunks."""
    if not model:
        raise ValueError("Set finetune.qa_model or OPENAI_QA_MODEL to a stronger QA generation model")
    if questions_per_chunk < 1 or chunks_per_request < 1:
        raise ValueError("QA generation batch settings must be positive")
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if completion is None and not key:
        raise RuntimeError("Set OPENAI_API_KEY to generate QA candidate pairs")
    endpoint = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
    all_records: list[QARecord] = []

    def complete(messages: list[dict[str, str]]) -> str:
        if completion is not None:
            return completion(messages)
        body = json.dumps({"model": model, "temperature": 0,
                           "messages": messages}).encode("utf-8")
        request = urllib.request.Request(
            f"{endpoint}/chat/completions", data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"QA generation request failed: {exc}") from exc
        return result["choices"][0]["message"]["content"]

    for start in range(0, len(train_chunks), chunks_per_request):
        batch = train_chunks[start:start + chunks_per_request]
        allowed = {chunk.chunk_id for chunk in batch}
        source = [{"chunk_id": chunk.chunk_id, "text": chunk.text} for chunk in batch]
        messages = [
            {"role": "system", "content": (
                "Create answerable domain QA pairs using only the provided training excerpts. "
                f"Create exactly {questions_per_chunk} distinct questions per excerpt when possible. "
                "Every answer must be supported by its cited excerpt. Return only a JSON array of objects "
                "with question, concise answer, and gold_chunk_ids (array of exact supplied chunk IDs). "
                "Do not invent or cite any other chunk ID."
            )},
            {"role": "user", "content": json.dumps(source, ensure_ascii=False)},
        ]
        raw = complete(messages).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
        generated = json.loads(raw)
        if not isinstance(generated, list):
            raise TypeError("QA model response must be a JSON array")
        all_records.extend(validate_generated_qa(generated, allowed))
    return all_records


def write_qa(records: list[QARecord], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record.__dict__, ensure_ascii=False) + "\n")
