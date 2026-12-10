import json

import pytest

from domain_rag.eval import run as eval_runner
from domain_rag.eval.harness import REQUIRED_SYSTEMS, audit_retrieval_recall, run_evaluation
from domain_rag.ingest.pipeline import Chunk


class ModeRetriever:
    def __init__(self, results):
        self.results = results

    def retrieve(self, query, k=10, mode="hybrid"):
        return [(chunk, 1.0) for chunk in self.results[mode][:k]]


def test_evaluation_loads_chunks_from_configured_ingest_directory(tmp_path, monkeypatch):
    paths = []

    def fake_read_jsonl(path):
        paths.append(path)
        return [path.name]

    monkeypatch.setattr(eval_runner, "read_jsonl", fake_read_jsonl)
    train, test = eval_runner._load_corpus({"ingest": {"output_dir": "prepared/custom"}}, tmp_path)
    assert train == ["train_chunks.jsonl"]
    assert test == ["test_chunks.jsonl"]
    assert paths == [tmp_path / "prepared/custom/train_chunks.jsonl",
                     tmp_path / "prepared/custom/test_chunks.jsonl"]


def test_evaluation_rejects_frozen_gold_outside_held_out_chunks(tmp_path, monkeypatch):
    chunk = Chunk("heldout", "section", 1, "heldout:1", "held-out evidence")
    monkeypatch.setattr(eval_runner, "load_frozen_set", lambda *_args: [
        {"question_id": "q1", "question": "q?", "gold_chunk_ids": ["missing:1"]}
    ])
    monkeypatch.setattr(eval_runner, "_load_corpus", lambda *_args: ([Chunk("train", "s", 1, "train:1", "x")], [chunk]))
    config = {"evaluation": {"frozen_set_path": "ignored.jsonl", "sample_size": 10}}
    with pytest.raises(ValueError, match="outside the test split"):
        eval_runner.run(config, tmp_path)


def test_harness_scores_all_systems_on_identical_questions_and_writes_files(tmp_path):
    rows = [
        {"question_id": f"q{i}", "question": "What?", "gold_answer": "42", "gold_chunk_ids": ["c1"]}
        for i in range(9)
    ] + [{"question_id": "q9", "question": "Unknown?", "gold_answer": "", "gold_chunk_ids": [], "unanswerable": True}]

    def make_run(_row):
        return {"answer": "42" if _row["question_id"] != "q9" else "Insufficient evidence.",
                "citations": ["c1"] if _row["question_id"] != "q9" else [],
                "retrieved_chunk_ids": ["c1", "c2"], "peak_vram_gb": 1.25,
                "faithfulness": 1.0}

    systems = {name: make_run for name in REQUIRED_SYSTEMS}
    summary = run_evaluation(rows, systems, tmp_path, recall_k=10)
    assert summary["question_ids"] == [f"q{i}" for i in range(10)]
    assert set(summary["systems"]) == set(REQUIRED_SYSTEMS)
    for system in REQUIRED_SYSTEMS:
        result = json.loads((tmp_path / f"results_{system}.json").read_text(encoding="utf-8"))
        assert [row["question_id"] for row in result["results"]] == [f"q{i}" for i in range(10)]
        assert all("latency_ms" in row and "peak_vram_gb" in row for row in result["results"])
    assert summary["systems"]["base_model"]["metrics"]["abstention_accuracy"] == 1.0


def test_harness_requires_all_four_systems(tmp_path):
    try:
        run_evaluation([], {"base_model": lambda _: {}}, tmp_path)
    except ValueError as exc:
        assert "Missing required systems" in str(exc)
    else:
        raise AssertionError("Expected incomplete system set to fail")


@pytest.mark.parametrize("limit", [0, -1])
def test_frozen_set_rejects_non_positive_sample_limit(tmp_path, limit):
    with pytest.raises(ValueError, match="sample limit must be positive"):
        eval_runner.load_frozen_set(tmp_path / "not-read.jsonl", limit)


def test_retrieval_gate_requires_hybrid_recall_to_match_both_baselines():
    gold = Chunk("d", "s", 1, "gold", "answer")
    other = Chunk("x", "s", 1, "other", "other")
    rows = [{"question_id": "q", "question": "q", "gold_chunk_ids": ["gold"]}]
    good = ModeRetriever({"bm25": [gold], "dense": [other], "hybrid_rerank": [gold]})
    assert audit_retrieval_recall(rows, good, k=1) == {"bm25": 1.0, "dense": 0.0, "hybrid_rerank": 1.0}
    bad = ModeRetriever({"bm25": [gold], "dense": [other], "hybrid_rerank": [other]})
    with pytest.raises(AssertionError, match="hybrid_rerank Recall@K"):
        audit_retrieval_recall(rows, bad, k=1)
