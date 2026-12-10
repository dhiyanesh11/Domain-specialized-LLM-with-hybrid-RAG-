from domain_rag.ingest.pipeline import Chunk
from domain_rag.retrieval.bm25 import BM25Index
from domain_rag.retrieval.pipeline import HybridRetriever, reciprocal_rank_fusion


def corpus():
    return [
        Chunk("a", "manual", 1, "a:1", "The XR-4050 router resets when its blue status light flashes twice."),
        Chunk("b", "manual", 2, "b:1", "The battery warranty covers manufacturing defects for two years."),
        Chunk("c", "guide", 1, "c:1", "To reset the XR-4050, hold the blue reset button for ten seconds."),
    ]


class DenseStub:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k=10):
        return [(chunk, float(len(self.chunks) - i)) for i, chunk in enumerate(self.chunks[:k])]


class RerankStub:
    def rerank(self, query, chunks):
        return [(chunk, 1.0 / (i + 1)) for i, chunk in enumerate(reversed(chunks))]


def test_verbatim_bm25_query_returns_source_first():
    chunks = corpus()
    results = BM25Index(chunks).search("router resets blue status light flashes twice")
    assert results[0][0].chunk_id == "a:1"


def test_rrf_deduplicates_and_sorts_by_fused_score():
    a, b, c = corpus()
    fused = reciprocal_rank_fusion([(a, 2), (b, 1)], [(b, 5), (a, 4), (c, 3)])
    assert len({chunk.chunk_id for chunk, _ in fused}) == len(fused)
    assert fused[0][0].chunk_id == "a:1"
    assert [score for _, score in fused] == sorted((score for _, score in fused), reverse=True)


def test_retrieval_modes_share_one_interface():
    chunks = corpus()
    retriever = HybridRetriever(BM25Index(chunks), DenseStub([chunks[2], chunks[0], chunks[1]]), RerankStub())
    assert retriever.retrieve("XR-4050 reset", 2, "bm25")[0][0].chunk_id == "c:1"
    assert len(retriever.retrieve("reset", 2, "dense")) == 2
    assert len(retriever.retrieve("reset", 2, "hybrid")) == 2
    assert len(retriever.retrieve("reset", 2, "hybrid_rerank")) == 2
