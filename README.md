# Domain-specialized LLM with Hybrid RAG

Build a small domain-specific assistant with document-grounded answers, citations, abstention, and evaluation. The pipeline is designed for a 6 GB GPU and QLoRA fine-tuning of Qwen2.5-1.5B.

## Completed modules

1. **Document ingestion:** extracts PDF and HTML content, chunks by the configured Qwen tokenizer, attaches stable source metadata, splits entire documents into train and test sets, and validates frozen evaluation references against held-out chunks.
2. **Retrieval:** provides BM25, Qdrant dense search, reciprocal rank fusion, cross-encoder reranking, and one `retrieve(query, k, mode)` API for `bm25`, `dense`, `hybrid`, and `hybrid_rerank`.

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ingest,retrieval,dev]"
```

Put source PDFs or HTML files in `data/raw/`. Do not commit private or licensed source documents. Frozen evaluation data under `data/eval/` is intentionally ignored by Git.

## Configuration

Pipeline settings live in `configs/pipeline.yaml`. Load and validate them with:

```python
from domain_rag.config import load_config
config = load_config("configs/pipeline.yaml")
```

Start a local Qdrant instance before building a retrieval index. Retrieval components can be constructed with `build_retriever(config, chunks)` from `domain_rag.retrieval.pipeline`; it upserts chunks to the configured collection and initializes BM25 and the cross-encoder.

## Checkpoints

Run unit tests with `pytest`. GPU checks and full model training require a local CUDA-enabled PyTorch environment; those are not run as part of CPU-only setup.
