import json

from fastapi.testclient import TestClient

from api.app import create_app
from domain_rag.ingest.pipeline import Chunk


class RetrieverStub:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query, k=10, mode="hybrid"):
        return [(chunk, 1.0) for chunk in self.chunks[:k]]


class GeneratorStub:
    def __init__(self, text):
        self.text = text

    def generate(self, prompt):
        return self.text


class VerifierStub:
    def verify(self, answer, citation_ids, chunks):
        return {"answer": answer, "citations": citation_ids, "supported_fraction": 1.0,
                "abstained": False, "claims": []}


def config():
    return {"retrieval": {"mode": "hybrid", "top_k": 5},
            "verification": {"nli_model": "stub", "supported_fraction_threshold": 0.6,
                             "entailment_threshold": 0.7}}


def test_health_reports_model_and_index_loaded():
    chunk = Chunk("doc", "section", 1, "doc:1", "body")
    client = TestClient(create_app(config(), retriever=RetrieverStub([chunk]), generator=GeneratorStub("{}"),
                                   verifier=VerifierStub()))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True, "index_loaded": True}


def test_query_returns_schema_and_only_retrieved_citations():
    chunk = Chunk("doc", "section", 3, "doc:1", "The device uses a 12 volt supply.")
    generator = GeneratorStub(json.dumps({"answer": "It uses 12 volts [doc:1].", "citations": ["doc:1", "invented:0"], "confidence": 0.9}))
    client = TestClient(create_app(config(), retriever=RetrieverStub([chunk]), generator=generator,
                                   verifier=VerifierStub()))
    response = client.post("/query", json={"question": "What supply?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("It uses")
    assert [citation["chunk_id"] for citation in body["citations"]] == ["doc:1"]
    assert body["citations"][0]["page"] == 3


def test_api_loads_chunks_from_configured_ingest_directory(tmp_path, monkeypatch):
    import api.app as api_module

    chunk = Chunk("doc", "section", 1, "doc:1", "body")
    loaded_paths = []
    monkeypatch.setattr(api_module, "read_jsonl", lambda path: loaded_paths.append(path) or [chunk])
    monkeypatch.setattr(api_module, "build_retriever", lambda _config, chunks: RetrieverStub(chunks))
    create_app({**config(), "ingest": {"output_dir": "prepared/custom"}}, tmp_path,
               generator=GeneratorStub("{}"), verifier=VerifierStub())
    assert loaded_paths == [tmp_path / "prepared/custom/train_chunks.jsonl",
                            tmp_path / "prepared/custom/test_chunks.jsonl"]
