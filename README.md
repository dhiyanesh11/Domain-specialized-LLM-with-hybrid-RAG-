# Domain-specialized LLM with Hybrid RAG

Build a small domain-specific assistant with document-grounded answers, citations, abstention, and evaluation. The pipeline is designed for a 6 GB GPU and QLoRA fine-tuning of Qwen2.5-1.5B.

## Implemented modules

1. **Document ingestion:** extracts PDF and HTML content, chunks by the configured Qwen tokenizer, attaches stable source metadata, splits entire documents into train and test sets, and validates frozen evaluation references against held-out chunks.
2. **Retrieval:** provides BM25, Qdrant dense search, reciprocal rank fusion, cross-encoder reranking, and one `retrieve(query, k, mode)` API for `bm25`, `dense`, `hybrid`, and `hybrid_rerank`.
3. **RAFT fine-tuning:** assembles train-only QA with gold chunks and distractors, creates evidence-free abstention examples, writes a deterministic human spot-check sample, and trains a 4-bit QLoRA adapter with gradient checkpointing on CUDA.
4. **RAG API:** wires retrieval to base or adapter inference and returns structured answers with citations restricted to retrieved chunks.
5. **Claim verification:** splits answers into claims, verifies cited evidence with an NLI cross encoder, removes unsupported claims, and abstains below the configured support threshold.
6. **Evaluation and dashboard:** compares base, RAG-only, fine-tuned-only, and hybrid systems on identical frozen question IDs, writing per-system metrics and question-level results for the Streamlit dashboard.
7. **Deployment:** includes CUDA-enabled API and dashboard containers with Qdrant persistence and health checks.

The modules have unit-tested implementations, but not every end-to-end checkpoint has passed. The local RTX 4050 smoke test loaded the 4-bit base model and generated a sentence within its VRAM limit. QLoRA training then hit a Windows access violation inside Transformers while loading a model shard, so no adapter or training metrics are claimed. Source documents and a frozen evaluation set have not been supplied, and Docker is unavailable in the current environment.

| Checkpoint | Current evidence |
| --- | --- |
| Ingestion | Unit tests pass; corpus-dependent checks await input documents and frozen evaluation rows. |
| Retrieval | Unit tests pass; real Qdrant and dense paraphrase checks await a running Qdrant service and corpus. |
| QLoRA | Training code and data checks are implemented; a complete GPU training run is still pending. |
| API and verification | Route, schema, citation-filtering, and verifier unit tests pass; full model/index startup is pending. |
| Evaluation and dashboard | Harness and dashboard are implemented; the frozen-set benchmark has not run. |
| Docker | Compose files are implemented; service startup has not been verified because Docker is unavailable. |

## Architecture

```mermaid
flowchart LR
  Docs[PDF / HTML] --> Ingest[Extract, clean, chunk]
  Ingest --> Split[Train / held-out split]
  Split --> BM25[BM25 index]
  Split --> Qdrant[Qdrant + BGE embeddings]
  BM25 --> RRF[Reciprocal rank fusion]
  Qdrant --> RRF
  RRF --> Rerank[Cross-encoder reranker]
  Rerank --> Prompt[Grounded prompt]
  Prompt --> Model[Qwen base or QLoRA adapter]
  Model --> Verify[Claim-level NLI verification]
  Verify --> API[FastAPI]
  API --> Dashboard[Streamlit]
  Verify --> Eval[Shared-set evaluation]
  Eval --> Dashboard
```

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[ingest,retrieval,finetune,api,dashboard,dev]"
```

Install the CUDA build before project extras on Windows so pip does not select a CPU-only PyTorch wheel. The command follows the [official PyTorch 2.12.1 CUDA 13.0 install instructions](https://pytorch.org/get-started/previous-versions/).

Put source PDFs or HTML files in `data/raw/`. Do not commit private or licensed source documents. Frozen evaluation data under `data/eval/` is intentionally ignored by Git.

## Configuration

Pipeline settings live in `configs/pipeline.yaml`. Load and validate them with:

```python
from domain_rag.config import load_config
config = load_config("configs/pipeline.yaml")
```

Start a local Qdrant instance before building a retrieval index. Retrieval components can be constructed with `build_retriever(config, chunks)` from `domain_rag.retrieval.pipeline`; it upserts chunks to the configured collection and initializes BM25 and the cross-encoder.

## Checkpoints

Run unit tests with `pytest`. To create candidate pairs from train chunks only, set `OPENAI_API_KEY` and `OPENAI_QA_MODEL`, then run `python -m domain_rag.finetune.prepare_data --generate-qa`. Review `qa_generated.jsonl` and save the approved records to `qa_reviewed.jsonl`. Add any intentionally unanswerable questions to that reviewed file. Run `python -m domain_rag.finetune.prepare_data --build-raft`, manually inspect `raft_review_sample.jsonl`, and copy the approved candidate to `raft_train.jsonl`. The tool never reads evaluation files during QA generation or RAFT assembly. Train with `python -m domain_rag.finetune.train` in a CUDA-enabled PyTorch environment.

Run `python -m domain_rag.check_gpu --load-model` on the RTX 4050 to verify the configured 4-bit Qwen model generates a sentence within the smoke-test VRAM ceiling.

After generating a frozen eval set and a fine-tuned adapter, run `python -m domain_rag.eval.run --sample-size 10`. Set `evaluation.judge_model` and `OPENAI_API_KEY` to use an external model judge; otherwise answer correctness uses normalized exact match. Results are written under `outputs/evaluation/`. Launch the dashboard with `streamlit run dashboard/app.py`.

## Docker

Run ingestion first so `data/processed/train_chunks.jsonl` and `test_chunks.jsonl` exist. Then run:

```powershell
docker compose up --build
```

The API is at `http://localhost:8000`, the dashboard is at `http://localhost:8501`, and Qdrant is at `http://localhost:6333`. Docker Desktop with WSL 2 GPU support and a compatible NVIDIA driver is required for the model container. The image uses an official CUDA-enabled PyTorch runtime, and downloaded model weights are kept in a named volume.

## Benchmarks

No benchmark numbers are included yet. Run the shared frozen set after adding the corpus, reviewing QA, and completing local adapter training; the harness writes the measured comparisons and per-question results to `outputs/evaluation/`.
