"""Configuration loading and validation."""

from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS = {
    "project": {"seed", "log_level"},
    "ingest": {"input_dir", "output_dir", "chunk_size", "chunk_overlap", "train_fraction"},
    "retrieval": {"mode", "qdrant_url", "collection", "embedding_model", "reranker_model", "top_k", "rrf_k"},
    "generation": {"base_model", "load_in_4bit", "max_new_tokens", "vram_limit_gb",
                   "bnb_quant_type", "bnb_double_quant", "compute_dtype", "cpu_memory_limit_gb",
                   "smoke_vram_limit_gb"},
    "finetune": {"train_file", "qa_model", "qa_output_file", "qa_reviewed_file", "raft_candidate_file",
                 "review_sample_file", "qa_chunks_per_request", "qa_per_chunk", "distractor_count",
                 "adapter_output_dir", "max_steps", "per_device_train_batch_size",
                 "gradient_accumulation_steps", "max_seq_length", "learning_rate", "lora_rank",
                 "lora_alpha", "lora_dropout", "warmup_ratio", "scheduler", "logging_steps",
                 "save_steps", "optimizer", "bnb_quant_type", "bnb_double_quant", "compute_dtype",
                 "cpu_memory_limit_gb", "target_modules"},
    "verification": {"nli_model", "supported_fraction_threshold", "entailment_threshold"},
    "evaluation": {"frozen_set_path", "sample_size", "output_dir", "recall_k", "judge_model"},
}


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration and fail early when required settings are absent."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise TypeError(f"Configuration must be a YAML mapping: {config_path}")
    for section, keys in REQUIRED_KEYS.items():
        values = config.get(section)
        if not isinstance(values, dict):
            raise TypeError(f"Missing configuration section: {section}")
        missing = keys - values.keys()
        if missing:
            raise ValueError(f"Missing keys in {section}: {', '.join(sorted(missing))}")
    ingest = config["ingest"]
    if ingest["chunk_size"] <= 0 or not 0 <= ingest["chunk_overlap"] < ingest["chunk_size"]:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
    if not 0 < ingest["train_fraction"] < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if config["retrieval"]["mode"] not in {"bm25", "dense", "hybrid", "hybrid_rerank"}:
        raise ValueError("retrieval.mode must be bm25, dense, hybrid, or hybrid_rerank")
    fine = config["finetune"]
    if fine["distractor_count"] not in (2, 3):
        raise ValueError("finetune.distractor_count must be 2 or 3")
    if fine["qa_chunks_per_request"] < 1 or fine["qa_per_chunk"] < 1:
        raise ValueError("QA generation batch size and questions per chunk must be positive")
    if not config["generation"]["load_in_4bit"]:
        raise ValueError("generation.load_in_4bit must be true for this 6 GB GPU project")
    if not 0 < config["generation"]["vram_limit_gb"] <= 6:
        raise ValueError("generation.vram_limit_gb must be positive and no greater than 6 GB")
    if config["generation"]["compute_dtype"] not in {"float16", "bfloat16"}:
        raise ValueError("generation.compute_dtype must be float16 or bfloat16")
    if config["retrieval"]["top_k"] < 1 or config["retrieval"]["rrf_k"] < 1:
        raise ValueError("retrieval.top_k and retrieval.rrf_k must be positive")
    for key in ("supported_fraction_threshold", "entailment_threshold"):
        if not 0 <= config["verification"][key] <= 1:
            raise ValueError(f"verification.{key} must be between 0 and 1")
    if config["finetune"]["compute_dtype"] not in {"float16", "bfloat16"}:
        raise ValueError("finetune.compute_dtype must be float16 or bfloat16")
    if config["finetune"]["max_seq_length"] <= 0 or config["finetune"]["max_steps"] <= 0:
        raise ValueError("finetune.max_seq_length and max_steps must be positive")
    for key in ("per_device_train_batch_size", "gradient_accumulation_steps", "logging_steps", "save_steps",
                "lora_rank", "lora_alpha"):
        if fine[key] <= 0:
            raise ValueError(f"finetune.{key} must be positive")
    if fine["learning_rate"] <= 0 or not 0 <= fine["lora_dropout"] < 1:
        raise ValueError("finetune.learning_rate must be positive and lora_dropout must be in [0, 1)")
    if not 0 <= fine["warmup_ratio"] < 1:
        raise ValueError("finetune.warmup_ratio must be in [0, 1)")
    if config["generation"]["smoke_vram_limit_gb"] <= 0:
        raise ValueError("generation.smoke_vram_limit_gb must be positive")
    if config["evaluation"]["sample_size"] <= 0 or config["evaluation"]["recall_k"] <= 0:
        raise ValueError("evaluation.sample_size and evaluation.recall_k must be positive")
    return config
