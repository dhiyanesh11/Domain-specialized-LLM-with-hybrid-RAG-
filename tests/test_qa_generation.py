import json

import pytest

from domain_rag.finetune.prepare_data import load_isolated_chunks
from domain_rag.finetune.qa_generation import generate_qa_pairs, validate_generated_qa
from domain_rag.ingest.pipeline import Chunk, write_jsonl


def test_qa_generation_sends_only_passed_train_chunks_and_validates_citations():
    train = [Chunk("train-doc", "s", 1, "train:1", "The valve opens at 4 bar.")]
    seen = []

    def completion(messages):
        seen.append(json.loads(messages[1]["content"]))
        return json.dumps([{"question": "At what pressure does the valve open?",
                            "answer": "The valve opens at 4 bar.",
                            "gold_chunk_ids": ["train:1"]}])

    rows = generate_qa_pairs(train, "judge-model", completion=completion)
    assert len(rows) == 1
    assert seen[0][0]["chunk_id"] == "train:1"
    assert rows[0].gold_chunk_ids == ["train:1"]


def test_qa_generator_cannot_cite_unknown_or_held_out_chunk():
    with pytest.raises(ValueError, match="non-train chunks"):
        validate_generated_qa([{"question": "q", "answer": "a", "gold_chunk_ids": ["test:1"]}],
                              {"train:1"})


@pytest.mark.parametrize("row", [
    {"question": 42, "answer": "answer", "gold_chunk_ids": ["train:1"]},
    {"question": "question", "answer": None, "gold_chunk_ids": ["train:1"]},
    {"question": "question", "answer": "answer", "gold_chunk_ids": [""]},
])
def test_qa_generator_rejects_malformed_field_types(row):
    with pytest.raises(ValueError, match="missing a question, answer, or gold chunks"):
        validate_generated_qa([row], {"train:1"})


def test_preparation_rejects_train_test_document_leakage(tmp_path):
    base = tmp_path / "prepared"
    train = [Chunk("shared-doc", "s", 1, "shared:train", "training text")]
    test = [Chunk("shared-doc", "s", 2, "shared:test", "held-out text")]
    write_jsonl(train, base / "train_chunks.jsonl")
    write_jsonl(test, base / "test_chunks.jsonl")
    with pytest.raises(ValueError, match="Document leakage across train and test"):
        load_isolated_chunks({"ingest": {"output_dir": "prepared"}}, tmp_path)
