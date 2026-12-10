"""Local 4-bit causal language model inference."""

from __future__ import annotations

from pathlib import Path


def resolve_model_settings(config: dict, project_root: str | Path = ".") -> tuple[str, str | None]:
    """Resolve base model and optional adapter path from configuration."""
    settings = config["generation"]
    adapter = settings.get("adapter_path")
    if adapter:
        adapter_path = Path(adapter)
        if not adapter_path.is_absolute():
            adapter_path = Path(project_root) / adapter_path
        if not adapter_path.is_dir():
            raise FileNotFoundError(f"Configured adapter directory does not exist: {adapter_path}")
        return settings["base_model"], str(adapter_path)
    return settings["base_model"], None


class LocalGenerator:
    def __init__(self, config: dict, project_root: str | Path = "."):
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError("Local generation requires `pip install -e .[finetune]`") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("Local model inference requires a CUDA device")
        base_model, adapter_path = resolve_model_settings(config, project_root)
        memory_limit = config["generation"]["vram_limit_gb"]
        settings = config["generation"]
        compute_dtype = getattr(torch, settings["compute_dtype"])
        quantization = BitsAndBytesConfig(load_in_4bit=settings["load_in_4bit"],
                                          bnb_4bit_quant_type=settings["bnb_quant_type"],
                                          bnb_4bit_use_double_quant=settings["bnb_double_quant"],
                                          bnb_4bit_compute_dtype=compute_dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=quantization, device_map="auto",
            max_memory={0: f"{memory_limit}GiB", "cpu": f"{settings['cpu_memory_limit_gb']}GiB"},
            dtype=compute_dtype,
            low_cpu_mem_usage=True,
        )
        if adapter_path:
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.max_new_tokens = config["generation"]["max_new_tokens"]

    def generate(self, prompt: str) -> str:
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                         do_sample=False, temperature=None, top_p=None, top_k=None,
                                         pad_token_id=self.tokenizer.eos_token_id)
        generated = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()
