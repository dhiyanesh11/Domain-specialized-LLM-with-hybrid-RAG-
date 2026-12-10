"""Report CUDA device availability and memory for the local training checkpoint."""

import json


def main() -> None:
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


if __name__ == "__main__":
    main()
