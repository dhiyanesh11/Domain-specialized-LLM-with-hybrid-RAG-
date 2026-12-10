"""QLoRA fine-tuning entry point for prepared RAFT JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def tokenize_raft_record(row: dict, tokenizer, max_length: int) -> dict:
    """Keep the answer trainable when long evidence must be trimmed to the sequence limit."""
    if max_length < 2:
        raise ValueError("max_length must leave room for both prompt and answer tokens")
    cited_ids = set(row.get("cited_chunk_ids", []))
    context_parts = sorted(row["context"], key=lambda part: part["chunk_id"] not in cited_ids)
    context = "\n\n".join(f"[{part['chunk_id']}] {part['text']}" for part in context_parts)
    user_text = ("Answer only from the supplied evidence. Cite every answer with the supporting "
                 "chunk ID in square brackets. If evidence is insufficient, say so.\n\n"
                 f"Evidence:\n{context}\n\nQuestion: {row['question']}")
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": user_text}],
                                           tokenize=False, add_generation_prompt=True)
    complete = tokenizer.apply_chat_template([
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": row["answer"]},
    ], tokenize=False, add_generation_prompt=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    complete_ids = tokenizer(complete, add_special_tokens=False)["input_ids"]
    if complete_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat template prompt is not a prefix of the completed training example")
    answer_ids = complete_ids[len(prompt_ids):]
    if not answer_ids:
        raise ValueError("Training example has no answer tokens")
    if len(answer_ids) >= max_length:
        raise ValueError("Answer tokens exceed max_seq_length; shorten this reviewed training answer")

    prompt_budget = max_length - len(answer_ids)
    if len(prompt_ids) > prompt_budget:
        prefix_size = min(64, prompt_budget // 4)
        suffix_size = min(256, prompt_budget - prefix_size)
        middle_size = prompt_budget - prefix_size - suffix_size
        prompt_ids = (prompt_ids[:prefix_size]
                      + prompt_ids[prefix_size:prefix_size + middle_size]
                      + (prompt_ids[-suffix_size:] if suffix_size else []))

    input_ids = list(prompt_ids) + list(answer_ids)
    labels = [-100] * len(prompt_ids) + list(answer_ids)
    if len(input_ids) > max_length or all(label == -100 for label in labels):
        raise ValueError("Truncated training example has no trainable answer tokens")
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def training_precision_flags(compute_dtype: str) -> dict[str, bool]:
    """Map the configured quantized compute dtype to mutually exclusive Trainer flags."""
    if compute_dtype not in {"float16", "bfloat16"}:
        raise ValueError("compute_dtype must be float16 or bfloat16")
    return {"fp16": compute_dtype == "float16", "bf16": compute_dtype == "bfloat16"}


def train(config: dict, project_root: str | Path = ".") -> dict:
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForSeq2Seq,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError("Training requires `pip install -e .[finetune]` in a CUDA-ready environment") from exc

    base = Path(project_root)
    settings = config["finetune"]
    generation = config["generation"]
    if not generation["load_in_4bit"]:
        raise ValueError("QLoRA requires generation.load_in_4bit=true")
    source = base / settings["train_file"]
    if not source.is_file():
        raise FileNotFoundError(f"RAFT training data not found: {source}")
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA training requires CUDA; no CUDA device is available")
    device_props = torch.cuda.get_device_properties(0)
    device_gb = device_props.total_memory / (1024 ** 3)
    if device_gb > generation["vram_limit_gb"] + 0.5:
        # The configured ceiling is a cap on intended usage, not a ban on larger cards.
        max_memory = {0: f"{generation['vram_limit_gb']}GiB",
                      "cpu": f"{generation['cpu_memory_limit_gb']}GiB"}
    else:
        max_memory = {0: f"{min(generation['vram_limit_gb'], device_gb - 0.25):.1f}GiB",
                      "cpu": f"{generation['cpu_memory_limit_gb']}GiB"}

    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"RAFT training file is empty: {source}")
    tokenizer = AutoTokenizer.from_pretrained(generation["base_model"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    compute_dtype = getattr(torch, settings["compute_dtype"])
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=settings["bnb_quant_type"],
                                      bnb_4bit_use_double_quant=settings["bnb_double_quant"],
                                      bnb_4bit_compute_dtype=compute_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        generation["base_model"], quantization_config=quantization, device_map="auto", max_memory=max_memory,
        dtype=compute_dtype, low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=settings["lora_rank"], lora_alpha=settings["lora_alpha"], lora_dropout=settings["lora_dropout"],
        bias="none", task_type="CAUSAL_LM",
        target_modules=settings["target_modules"],
    ))

    max_length = settings["max_seq_length"]
    def tokenize_record(row: dict) -> dict:
        return tokenize_raft_record(row, tokenizer, max_length)

    dataset = Dataset.from_list(records).map(tokenize_record, remove_columns=list(records[0].keys()))
    output_dir = base / settings["adapter_output_dir"]
    class LossRecorder(TrainerCallback):
        def __init__(self):
            self.history = []

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                self.history.append({"step": state.global_step, "loss": float(logs["loss"])})

    loss_recorder = LossRecorder()
    args = TrainingArguments(
        output_dir=str(output_dir), max_steps=settings["max_steps"],
        per_device_train_batch_size=settings["per_device_train_batch_size"],
        gradient_accumulation_steps=settings["gradient_accumulation_steps"],
        learning_rate=settings["learning_rate"], warmup_ratio=settings["warmup_ratio"],
        lr_scheduler_type=settings["scheduler"],
        logging_steps=settings["logging_steps"], save_steps=settings["save_steps"],
        save_total_limit=2, eval_strategy="no",
        **training_precision_flags(settings["compute_dtype"]), gradient_checkpointing=True,
        optim=settings["optimizer"], report_to="none", remove_unused_columns=False,
        dataloader_pin_memory=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
                      callbacks=[loss_recorder])
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    metrics = {**result.metrics, "peak_vram_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
               "gpu_name": torch.cuda.get_device_name(0), "examples": len(dataset),
               "loss_curve": loss_recorder.history}
    early_losses = [item["loss"] for item in loss_recorder.history if item["step"] <= 300]
    metrics["loss_decreased_first_300_steps"] = (
        sum(early_losses[-3:]) / len(early_losses[-3:]) < sum(early_losses[:3]) / len(early_losses[:3])
        if len(early_losses) >= 6 else None
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a QLoRA adapter from RAFT examples")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    from domain_rag.config import load_config
    from domain_rag.logging_config import configure_logging
    config = load_config(args.config)
    configure_logging(config)
    print(json.dumps(train(config, args.root), indent=2))


if __name__ == "__main__":
    main()
