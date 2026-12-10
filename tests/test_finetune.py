import pytest

from domain_rag.finetune.raft import QARecord, build_raft_examples, validate_train_eval_isolation
from domain_rag.ingest.pipeline import Chunk


def test_raft_answers_cite_gold_chunks_present_in_context():
    chunks = [Chunk(f"d{i}", "section", 1, f"d{i}:0", f"evidence {i}") for i in range(5)]
    qa = [QARecord("What is the value?", "The value is 7.", ["d0:0"])]
    example = build_raft_examples(qa, chunks, distractor_count=3)[0]
    context_ids = {part["chunk_id"] for part in example.context}
    assert "d0:0" in context_ids
    assert "[d0:0]" in example.answer
    assert len(context_ids) == 4


def test_unanswerable_example_uses_only_distractors_and_abstains():
    chunks = [Chunk(f"d{i}", "section", 1, f"d{i}:0", f"evidence {i}") for i in range(4)]
    example = build_raft_examples([QARecord("Unknown?", "", [], True)], chunks, 3)[0]
    assert example.unanswerable
    assert example.cited_chunk_ids == []
    assert "Insufficient evidence" in example.answer


def test_train_questions_cannot_cite_held_out_document():
    train = [Chunk("train", "s", 1, "train:0", "evidence")]
    test = [Chunk("test", "s", 1, "test:0", "held out")]
    with pytest.raises(ValueError, match="outside the train split"):
        validate_train_eval_isolation(train, test, [QARecord("q", "a", ["test:0"])])


def test_raft_requires_two_or_three_distractors():
    chunks = [Chunk(f"d{i}", "section", 1, f"d{i}:0", f"evidence {i}") for i in range(5)]
    with pytest.raises(ValueError, match="two or three distractor"):
        build_raft_examples([QARecord("q", "a", ["d0:0"])], chunks, distractor_count=1)
