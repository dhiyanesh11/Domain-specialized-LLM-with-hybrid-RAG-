# Domain-specialized LLM with Hybrid RAG

Build a small domain-specific assistant with document-grounded answers, citations, abstention, and evaluation. The pipeline is designed for a 6 GB GPU and QLoRA fine-tuning of Qwen2.5-1.5B.

## Status

Module 1 (document ingestion) is in progress. It supports PDF and HTML extraction, tokenizer-aware chunking, stable chunk metadata, document-level train/test splits, and eval-gold validation. Later modules will add hybrid retrieval, RAFT fine-tuning, the API, claim verification, evaluation, and containerization.

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ingest,dev]"
```

Put source PDFs or HTML files in `data/raw/`. Do not commit private or licensed source documents. Frozen evaluation data under `data/eval/` is intentionally ignored by Git.

## Configuration

Pipeline settings live in `configs/pipeline.yaml`. Load and validate them with:

```python
from domain_rag.config import load_config
config = load_config("configs/pipeline.yaml")
```

## Checkpoints

Run unit tests with `pytest`. GPU checks and full model training require a local CUDA-enabled PyTorch environment; those are not run as part of CPU-only setup.
