"""Run the four required systems on the frozen evaluation set."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from domain_rag.config import load_config
from domain_rag.eval.harness import audit_retrieval_recall, load_frozen_set, run_evaluation
from domain_rag.eval.judge import OpenAICompatibleJudge
from domain_rag.generation import LocalGenerator
from domain_rag.ingest.pipeline import Chunk, read_jsonl, validate_eval_gold
from domain_rag.logging_config import configure_logging
from domain_rag.retrieval.pipeline import build_retriever
from domain_rag.verify.nli import NLIClaimVerifier


class ModelPool:
    """Keep one local model resident at a time to stay within the 6 GB target."""

    def __init__(self, config: dict, root: Path):
        self.config, self.root = config, root
        self.active_key = None
        self.generator = None

    def generate(self, use_adapter: bool, prompt: str) -> str:
        key = "adapter" if use_adapter else "base"
        if key != self.active_key:
            self.generator = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            local_config = json.loads(json.dumps(self.config))
            generation = local_config["generation"]
            if use_adapter:
                adapter = generation.get("adapter_path") or local_config["finetune"]["adapter_output_dir"]
                if not (self.root / adapter).is_dir():
                    raise FileNotFoundError(f"Fine-tuned adapter is missing: {self.root / adapter}")
                generation["adapter_path"] = adapter
            else:
                generation["adapter_path"] = None
            self.generator = LocalGenerator(local_config, self.root)
            self.active_key = key
        return self.generator.generate(prompt)


def _load_corpus(config: dict, root: Path) -> tuple[list[Chunk], list[Chunk]]:
    """Load the prepared train and test chunks from the configured ingestion path."""
    output_dir = root / config["ingest"]["output_dir"]
    train = read_jsonl(output_dir / "train_chunks.jsonl")
    test = read_jsonl(output_dir / "test_chunks.jsonl")
    return train, test


def run(config: dict, project_root: str | Path = ".", sample_size: int | None = None) -> dict:
    root = Path(project_root)
    evaluation = config["evaluation"]
    limit = sample_size if sample_size is not None else evaluation["sample_size"]
    rows = load_frozen_set(root / evaluation["frozen_set_path"], limit)
    train_chunks, test_chunks = _load_corpus(config, root)
    validate_eval_gold(rows, test_chunks)
    chunks = train_chunks + test_chunks
    retriever = build_retriever(config, chunks)
    retrieval_report = audit_retrieval_recall(rows, retriever, evaluation["recall_k"])
    retrieval_path = root / evaluation["output_dir"] / "retrieval_modes.json"
    retrieval_path.parent.mkdir(parents=True, exist_ok=True)
    retrieval_path.write_text(json.dumps(retrieval_report, indent=2), encoding="utf-8")
    pool = ModelPool(config, root)
    verifier_settings = config["verification"]
    verifier = NLIClaimVerifier(verifier_settings["nli_model"],
                                verifier_settings["supported_fraction_threshold"],
                                verifier_settings["entailment_threshold"])

    def execute(use_adapter: bool, use_retrieval: bool, check_evidence: bool):
        def system(row: dict) -> dict:
            from api.app import _parse_generation, _prompt

            question = row["question"]
            found = (retriever.retrieve(question, evaluation["recall_k"], config["retrieval"]["mode"])
                     if use_retrieval else [])
            retrieved_chunks = [chunk for chunk, _ in found]
            if use_retrieval:
                generated = pool.generate(use_adapter, _prompt(question, retrieved_chunks))
                parsed = _parse_generation(generated, {chunk.chunk_id for chunk in retrieved_chunks})
            else:
                generated = pool.generate(use_adapter, _prompt(question, []))
                parsed = _parse_generation(generated, set())
            verified = verifier.verify(parsed["answer"], parsed["citations"], retrieved_chunks)
            final_answer = verified["answer"] if check_evidence else parsed["answer"]
            final_citations = verified["citations"] if check_evidence else parsed["citations"]
            return {"answer": final_answer, "citations": final_citations,
                    "retrieved_chunk_ids": [chunk.chunk_id for chunk in retrieved_chunks],
                    "abstained": verified["abstained"] if check_evidence else not bool(final_citations),
                    "faithfulness": verified["supported_fraction"]}
        return system

    judge = OpenAICompatibleJudge(evaluation["judge_model"]) if evaluation.get("judge_model") else None
    return run_evaluation(
        rows,
        {"base_model": execute(False, False, False), "rag_only": execute(False, True, False),
         "ft_only": execute(True, False, False), "hybrid": execute(True, True, True)},
        root / evaluation["output_dir"], evaluation["recall_k"], answer_judge=judge,
        faithfulness_judge=lambda row, result: result.get("faithfulness"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare base, RAG, fine-tuned, and hybrid systems")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--root", default=".")
    parser.add_argument("--sample-size", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config)
    summary = run(config, args.root, args.sample_size)
    print(json.dumps({"question_ids": summary["question_ids"], "systems": summary["systems"]}, indent=2))


if __name__ == "__main__":
    main()
