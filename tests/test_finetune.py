import pytest

from domain_rag.finetune.raft import QARecord, build_raft_examples, validate_train_eval_isolation
from domain_rag.finetune.train import tokenize_raft_record, training_precision_flags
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


def test_long_raft_prompt_preserves_question_and_answer_labels():
    class WhitespaceTokenizer:
        @staticmethod
        def apply_chat_template(messages, tokenize, add_generation_prompt):
            user = messages[0]["content"]
            if add_generation_prompt:
                return f"USER {user} ASSISTANT"
            return f"USER {user} ASSISTANT {messages[1]['content']} EOS"

        @staticmethod
        def __call__(text, add_special_tokens=False):
            return {"input_ids": text.split()}

    row = {"question": "QUESTION-NEEDED", "answer": "ANSWER-CITATION", "cited_chunk_ids": ["gold:1"],
           "context": [{"chunk_id": "d:1", "text": "distractor " * 40},
                       {"chunk_id": "gold:1", "text": "gold evidence " * 40}]}
    encoded = tokenize_raft_record(row, WhitespaceTokenizer(), max_length=24)
    trainable = [token for token, label in zip(encoded["input_ids"], encoded["labels"], strict=True)
                 if label != -100]
    assert len(encoded["input_ids"]) <= 24
    assert "QUESTION-NEEDED" in encoded["input_ids"]
    assert trainable == ["ANSWER-CITATION", "EOS"]


def test_raft_tokenization_rejects_answer_longer_than_sequence_limit():
    class WhitespaceTokenizer:
        @staticmethod
        def apply_chat_template(messages, tokenize, add_generation_prompt):
            if add_generation_prompt:
                return f"USER {messages[0]['content']} ASSISTANT"
            return f"USER {messages[0]['content']} ASSISTANT {messages[1]['content']}"

        @staticmethod
        def __call__(text, add_special_tokens=False):
            return {"input_ids": text.split()}

    row = {"question": "q", "answer": "too long answer", "cited_chunk_ids": [], "context": []}
    with pytest.raises(ValueError, match="Answer tokens exceed"):
        tokenize_raft_record(row, WhitespaceTokenizer(), max_length=3)


@pytest.mark.parametrize(("dtype", "expected"), [
    ("float16", {"fp16": True, "bf16": False}),
    ("bfloat16", {"fp16": False, "bf16": True}),
])
def test_training_precision_matches_configured_dtype(dtype, expected):
    assert training_precision_flags(dtype) == expected
