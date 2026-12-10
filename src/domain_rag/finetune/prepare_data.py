"""Generate candidate QA, then separately prepare human-reviewable RAFT candidates."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from domain_rag.config import load_config
from domain_rag.finetune.qa_generation import generate_qa_pairs, write_qa
from domain_rag.finetune.raft import (
    build_raft_examples,
    load_qa,
    validate_train_eval_isolation,
    write_raft,
    write_spot_check,
)
from domain_rag.ingest.pipeline import read_jsonl
from domain_rag.logging_config import configure_logging


def load_isolated_chunks(config: dict, root: str | Path):
    """Load prepared splits and fail before QA generation if any source document leaked."""
    base = Path(root) / config["ingest"]["output_dir"]
    train_chunks = read_jsonl(base / "train_chunks.jsonl")
    test_chunks = read_jsonl(base / "test_chunks.jsonl")
    validate_train_eval_isolation(train_chunks, test_chunks, [])
    return train_chunks, test_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate QA candidates or build RAFT review files")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--root", default=".")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--generate-qa", action="store_true")
    group.add_argument("--build-raft", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config)
    root = Path(args.root)
    settings = config["finetune"]
    train_chunks, _test_chunks = load_isolated_chunks(config, root)
    if args.generate_qa:
        model = settings.get("qa_model") or os.environ.get("OPENAI_QA_MODEL")
        records = generate_qa_pairs(train_chunks, model, settings["qa_per_chunk"],
                                    settings["qa_chunks_per_request"])
        destination = root / settings["qa_output_file"]
        write_qa(records, destination)
        print(f"Wrote {len(records)} candidate QA rows to {destination}; review them before training.")
        return

    reviewed = load_qa(root / settings["qa_reviewed_file"])
    examples = build_raft_examples(reviewed, train_chunks, settings["distractor_count"],
                                   config["project"]["seed"])
    candidate_path = root / settings["raft_candidate_file"]
    review_path = root / settings["review_sample_file"]
    write_raft(examples, candidate_path)
    write_spot_check(examples, review_path, config["evaluation"]["sample_size"],
                     config["project"]["seed"])
    print(f"Review {review_path}; only then copy the approved candidate to {root / settings['train_file']}.")


if __name__ == "__main__":
    main()
