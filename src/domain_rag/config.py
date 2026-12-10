"""Configuration loading and validation."""

from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS = {
    "project": {"seed", "log_level"},
    "ingest": {"input_dir", "output_dir", "chunk_size", "chunk_overlap", "train_fraction"},
    "retrieval": {"mode", "embedding_model", "top_k"},
    "generation": {"base_model", "load_in_4bit", "max_new_tokens", "vram_limit_gb"},
    "finetune": {"train_file", "adapter_output_dir", "max_steps", "per_device_train_batch_size",
                 "gradient_accumulation_steps", "max_seq_length", "learning_rate", "lora_rank",
                 "lora_alpha", "lora_dropout"},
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
    return config
