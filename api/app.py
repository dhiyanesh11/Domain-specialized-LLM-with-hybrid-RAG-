"""FastAPI app wiring retrieval, grounded generation, and structured response validation."""

import json
import re
from pathlib import Path
from typing import Any

from domain_rag.config import load_config
from domain_rag.generation import LocalGenerator
from domain_rag.ingest.pipeline import Chunk, read_jsonl
from domain_rag.retrieval.pipeline import HybridRetriever, build_retriever
from domain_rag.verify.nli import NLIClaimVerifier


def _prompt(question: str, retrieved: list[Chunk]) -> str:
    evidence = "\n\n".join(f"[{chunk.chunk_id}] {chunk.text}" for chunk in retrieved)
    return (
        "You answer questions using only the supplied evidence. If it does not support an answer, "
        "say 'Insufficient evidence.' Cite every factual claim with the exact chunk ID in square "
        "brackets. Return only JSON with keys answer (string), citations (array of chunk ID strings), "
        "and confidence (number from 0 to 1).\n\n"
        f"Evidence:\n{evidence}\n\nQuestion: {question}\nJSON:"
    )


def _parse_generation(text: str, allowed_ids: set[str]) -> dict[str, Any]:
    """Parse model JSON and remove any citation IDs outside the retrieved candidate set."""
    parsed: dict[str, Any]
    try:
        decoded = json.loads(text)
        parsed = decoded if isinstance(decoded, dict) else {}
    except json.JSONDecodeError:
        parsed = {}
    answer = parsed.get("answer") if isinstance(parsed.get("answer"), str) else text.strip()
    supplied = parsed.get("citations", [])
    if not isinstance(supplied, list):
        supplied = []
    citations: list[str] = []
    for item in supplied:
        chunk_id = item if isinstance(item, str) else item.get("chunk_id") if isinstance(item, dict) else None
        if chunk_id in allowed_ids and chunk_id not in citations:
            citations.append(chunk_id)
    if not citations:
        for chunk_id in re.findall(r"\[([^\]]+)\]", answer):
            if chunk_id in allowed_ids and chunk_id not in citations:
                citations.append(chunk_id)
    confidence = parsed.get("confidence", 0.0)
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        confidence = 0.0
    return {"answer": answer, "citations": citations, "confidence": confidence}


def create_app(
    config: dict | None = None,
    project_root: str | Path = ".",
    retriever: HybridRetriever | None = None,
    generator: Any = None,
    verifier: Any = None,
):
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise RuntimeError("The API requires `pip install -e .[api]`") from exc
    root = Path(project_root)
    settings = config or load_config(root / "configs/pipeline.yaml")
    if retriever is None:
        output_dir = root / settings["ingest"]["output_dir"]
        chunks = read_jsonl(output_dir / "train_chunks.jsonl")
        chunks += read_jsonl(output_dir / "test_chunks.jsonl")
        if not chunks:
            raise ValueError("No ingested chunks found. Run document ingestion before starting the API.")
        retriever = build_retriever(settings, chunks)
    if generator is None:
        generator = LocalGenerator(settings, root)
    if verifier is None:
        checks = settings["verification"]
        verifier = NLIClaimVerifier(checks["nli_model"], checks["supported_fraction_threshold"],
                                    checks["entailment_threshold"])

    class QueryRequest(BaseModel):
        question: str = Field(min_length=1, max_length=4000)
        top_k: int | None = Field(default=None, ge=1, le=100)
        mode: str | None = None

    class Citation(BaseModel):
        chunk_id: str
        doc_id: str
        section: str
        page: int | None

    class QueryResponse(BaseModel):
        answer: str
        citations: list[Citation]
        confidence: float = Field(ge=0.0, le=1.0)

    app = FastAPI(title="Domain RAG API", version="0.1.0")
    app.state.model_loaded = True
    app.state.index_loaded = True

    @app.get("/health")
    def health():
        healthy = app.state.model_loaded and app.state.index_loaded
        return {"status": "ok" if healthy else "starting", "model_loaded": app.state.model_loaded,
                "index_loaded": app.state.index_loaded}

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest):
        mode = request.mode or settings["retrieval"]["mode"]
        k = request.top_k or settings["retrieval"]["top_k"]
        try:
            results = retriever.retrieve(request.question, k=k, mode=mode)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        chunks = [chunk for chunk, _ in results]
        output = generator.generate(_prompt(request.question, chunks))
        parsed = _parse_generation(output, {chunk.chunk_id for chunk in chunks})
        verified = verifier.verify(parsed["answer"], parsed["citations"], chunks)
        citation_map = {chunk.chunk_id: chunk for chunk in chunks}
        citations = [
            {"chunk_id": chunk_id, "doc_id": citation_map[chunk_id].doc_id,
             "section": citation_map[chunk_id].section, "page": citation_map[chunk_id].page}
            for chunk_id in verified["citations"]
        ]
        confidence = 0.0 if verified["abstained"] else parsed["confidence"] * verified["supported_fraction"]
        return {"answer": verified["answer"], "citations": citations, "confidence": confidence}

    return app


def main() -> None:
    import uvicorn

    config = load_config("configs/pipeline.yaml")
    uvicorn.run(create_app(config), host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
