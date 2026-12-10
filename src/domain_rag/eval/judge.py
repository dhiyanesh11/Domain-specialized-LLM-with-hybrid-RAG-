"""Optional OpenAI-compatible model judge for answer correctness."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


class OpenAICompatibleJudge:
    """Score answer correctness using an OpenAI-compatible chat-completions endpoint."""

    def __init__(self, model: str, api_key: str | None = None, base_url: str | None = None,
                 timeout_seconds: float = 45.0):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout_seconds = timeout_seconds
        if not self.api_key:
            raise RuntimeError("Set OPENAI_API_KEY to use the external evaluation judge")

    def __call__(self, row: dict[str, Any], result: dict[str, Any]) -> float:
        prompt = {
            "question": row.get("question", ""),
            "reference_answer": row.get("gold_answer", ""),
            "candidate_answer": result.get("answer", ""),
        }
        body = json.dumps({
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "Judge whether the candidate answer correctly answers the question compared with the reference. Ignore wording differences. Return only JSON: {\"score\": 0 or 1, \"reason\": \"short reason\"}."},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"External judge request failed: {exc}") from exc
        content = payload["choices"][0]["message"]["content"]
        score = json.loads(content).get("score")
        if score not in (0, 1, 0.0, 1.0):
            raise ValueError(f"Judge returned a non-binary score: {score!r}")
        return float(score)
