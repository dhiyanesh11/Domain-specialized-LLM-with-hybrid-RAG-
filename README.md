# Domain-specialized LLM with Hybrid RAG

Build a small domain-specific assistant with document-grounded answers, citations, abstention, and evaluation. The pipeline targets a 6 GB GPU and QLoRA fine-tuning of Qwen2.5-1.5B.

## Module 1: document ingestion

The first module extracts PDF and HTML content, chunks by configured tokenizer units, attaches stable source metadata, splits entire documents into train and test sets, and validates frozen evaluation references against held-out chunks.

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ingest,dev]"
```

Place PDFs or HTML in `data/raw/`. Do not commit private or licensed source documents. The frozen evaluation directory is intentionally ignored by Git.

Settings live in `configs/pipeline.yaml`. Run the ingestion command with:

```powershell
python -m domain_rag.ingest --config configs/pipeline.yaml
```

Run unit tests with `pytest`. GPU checks and full model training require a local CUDA-enabled PyTorch environment.
