"""Report CUDA device availability and memory for the local training checkpoint."""

import argparse
import copy
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="Check CUDA and optionally test the configured 4-bit model")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--load-model", action="store_true", help="Generate one sentence and enforce the configured VRAM ceiling")
    args = parser.parse_args()
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Install a CUDA-enabled PyTorch build before running the GPU check") from exc
    result = {"cuda_available": torch.cuda.is_available(), "device_count": torch.cuda.device_count()}
    if torch.cuda.is_available():
        device = torch.cuda.get_device_properties(0)
        result.update({"device_name": device.name, "total_vram_gb": round(device.total_memory / (1024 ** 3), 2),
                       "compute_capability": f"{device.major}.{device.minor}"})
    print(json.dumps(result, indent=2))
    if not result["cuda_available"]:
        raise SystemExit(1)
    if args.load_model:
        from domain_rag.config import load_config
        from domain_rag.generation import LocalGenerator

        config = load_config(args.config)
        smoke_config = copy.deepcopy(config)
        smoke_config["generation"]["max_new_tokens"] = min(48, config["generation"]["max_new_tokens"])
        torch.cuda.reset_peak_memory_stats()
        generator = LocalGenerator(smoke_config)
        generated = generator.generate("Write one short factual sentence about a blue sky.")
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(json.dumps({"generated_sentence": generated, "peak_vram_gb": round(peak, 3)}, indent=2))
        if not generated or peak > config["generation"]["smoke_vram_limit_gb"]:
            raise SystemExit("4-bit model smoke check failed its output or VRAM limit")


if __name__ == "__main__":
    main()
