"""Composable retrieval modes and reciprocal rank fusion."""

from __future__ import annotations

import os
from typing import ClassVar, Protocol

from domain_rag.ingest.pipeline import Chunk
from domain_rag.retrieval.bm25 import BM25Index


class Searcher(Protocol):
    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]: ...


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[Chunk]) -> list[tuple[Chunk, float]]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Cross-encoder reranking requires `pip install -e .[retrieval]`") from exc
        self._model = CrossEncoder(model_name, device="cpu")

    def rerank(self, query: str, chunks: list[Chunk]) -> list[tuple[Chunk, float]]:
        if not chunks:
            return []
        scores = self._model.predict([(query, chunk.text) for chunk in chunks])
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda pair: float(pair[1]), reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked]


def reciprocal_rank_fusion(*rankings: list[tuple[Chunk, float]], rrf_k: int = 60) -> list[tuple[Chunk, float]]:
    """Fuse ranked result lists, deduplicate by chunk_id, and return descending RRF scores."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, (chunk, _) in enumerate(ranking, start=1):
            if chunk.chunk_id in seen:
                continue
            seen.add(chunk.chunk_id)
            chunks[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [(chunks[chunk_id], scores[chunk_id]) for chunk_id in ordered]


class HybridRetriever:
    """One switchable API for BM25, dense, hybrid, and hybrid plus reranking."""

    MODES: ClassVar[set[str]] = {"bm25", "dense", "hybrid", "hybrid_rerank"}

    def __init__(self, bm25: BM25Index, dense: Searcher | None = None, reranker: Reranker | None = None,
                 rrf_k: int = 60):
        if rrf_k < 1:
            raise ValueError("rrf_k must be positive")
        self.bm25, self.dense, self.reranker, self.rrf_k = bm25, dense, reranker, rrf_k

    def retrieve(self, query: str, k: int = 10, mode: str = "hybrid_rerank") -> list[tuple[Chunk, float]]:
        if mode not in self.MODES:
            raise ValueError(f"Unsupported retrieval mode {mode!r}; choose from {sorted(self.MODES)}")
        if k < 1:
            raise ValueError("k must be positive")
        if mode == "bm25":
            return self.bm25.search(query, k)
        if mode == "dense":
            return self._dense_searcher().search(query, k)
        sparse = self.bm25.search(query, k)
        dense = self._dense_searcher().search(query, k)
        fused = reciprocal_rank_fusion(sparse, dense, rrf_k=self.rrf_k)
        if mode == "hybrid":
            return fused[:k]
        if self.reranker is None:
            raise RuntimeError("hybrid_rerank mode requires a configured cross-encoder reranker")
        reranked = self.reranker.rerank(query, [chunk for chunk, _ in fused])
        return reranked[:k]

    def _dense_searcher(self) -> Searcher:
        if self.dense is None:
            raise RuntimeError("dense and hybrid modes require a dense vector searcher")
        return self.dense


def build_retriever(config: dict, chunks: list[Chunk]) -> HybridRetriever:
    """Construct configured sparse, Qdrant dense, and cross-encoder components."""
    from domain_rag.retrieval.qdrant_store import QdrantDenseStore

    settings = config["retrieval"]
    sparse = BM25Index(chunks)
    dense = QdrantDenseStore(os.environ.get("QDRANT_URL", settings["qdrant_url"]),
                             settings["collection"], settings["embedding_model"])
    dense.upsert(chunks)
    reranker = CrossEncoderReranker(settings["reranker_model"])
    return HybridRetriever(sparse, dense, reranker, settings["rrf_k"])
