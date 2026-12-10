"""Build citation-grounded RAFT examples from train-split chunks and reviewed QA."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from domain_rag.ingest.pipeline import Chunk


@dataclass(frozen=True)
class QARecord:
    question: str
    answer: str
    gold_chunk_ids: list[str]
    unanswerable: bool = False


@dataclass(frozen=True)
class RAFTExample:
    question: str
    answer: str
    context: list[dict[str, str]]
    cited_chunk_ids: list[str]
    unanswerable: bool


def validate_train_eval_isolation(train_chunks: list[Chunk], test_chunks: list[Chunk], qa: list[QARecord]) -> None:
    """Reject source document leakage and citations outside the training corpus."""
    train_docs = {chunk.doc_id for chunk in train_chunks}
    test_docs = {chunk.doc_id for chunk in test_chunks}
    if train_docs & test_docs:
        raise ValueError(f"Document leakage across train and test: {sorted(train_docs & test_docs)}")
    train_ids = {chunk.chunk_id for chunk in train_chunks}
    for index, item in enumerate(qa):
        if not item.question.strip():
            raise ValueError(f"QA row {index} has an empty question")
        if item.unanswerable and item.gold_chunk_ids:
            raise ValueError(f"Unanswerable QA row {index} must not name gold chunks")
        if not item.unanswerable and not item.gold_chunk_ids:
            raise ValueError(f"Answerable QA row {index} must name gold chunks")
        missing = set(item.gold_chunk_ids) - train_ids
        if missing:
            raise ValueError(f"QA row {index} cites chunks outside the train split: {sorted(missing)}")


def build_raft_examples(
    qa: list[QARecord], train_chunks: list[Chunk], distractor_count: int = 3, seed: int = 42
) -> list[RAFTExample]:
    """Attach each answer to its gold evidence plus distractors; create abstention-only contexts too."""
    if distractor_count not in (2, 3):
        raise ValueError("RAFT examples require two or three distractor chunks")
    chunks_by_id = {chunk.chunk_id: chunk for chunk in train_chunks}
    if len(chunks_by_id) != len(train_chunks):
        raise ValueError("Train chunks contain duplicate chunk IDs")
    rng = random.Random(seed)
    output: list[RAFTExample] = []
    validate_train_eval_isolation(train_chunks, [], qa)
    for row in qa:
        gold = [chunks_by_id[chunk_id] for chunk_id in row.gold_chunk_ids]
        gold_docs = {chunk.doc_id for chunk in gold}
        candidate = [chunk for chunk in train_chunks if chunk.chunk_id not in row.gold_chunk_ids
                     and (row.unanswerable or chunk.doc_id not in gold_docs)]
        if len(candidate) < distractor_count:
            raise ValueError(f"Not enough distractor chunks for question: {row.question}")
        distractors = rng.sample(candidate, distractor_count)
        evidence = gold + distractors
        rng.shuffle(evidence)
        context = [{"chunk_id": chunk.chunk_id, "text": chunk.text} for chunk in evidence]
        answer = row.answer.strip()
        if row.unanswerable:
            answer = "Insufficient evidence to answer the question."
        else:
            absent = set(row.gold_chunk_ids) - {entry["chunk_id"] for entry in context}
            if absent:
                raise AssertionError(f"Gold citations missing from context: {sorted(absent)}")
            answer = f"{answer} " + " ".join(f"[{chunk_id}]" for chunk_id in row.gold_chunk_ids)
        output.append(RAFTExample(row.question, answer.strip(), context,
                                  list(row.gold_chunk_ids), row.unanswerable))
    return output


def load_qa(path: str | Path) -> list[QARecord]:
    with Path(path).open(encoding="utf-8") as stream:
        return [QARecord(**json.loads(line)) for line in stream if line.strip()]


def write_raft(examples: list[RAFTExample], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        for example in examples:
            stream.write(json.dumps(asdict(example), ensure_ascii=False) + "\n")


def write_spot_check(examples: list[RAFTExample], path: str | Path, sample_size: int = 20, seed: int = 42) -> None:
    """Write a deterministic review sample for a human to inspect before training."""
    rng = random.Random(seed)
    sample = rng.sample(examples, min(sample_size, len(examples)))
    write_raft(sample, path)
