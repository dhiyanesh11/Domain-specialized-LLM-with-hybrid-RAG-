import uuid

from domain_rag.ingest.pipeline import Chunk
from domain_rag.retrieval.bm25 import BM25Index
from domain_rag.retrieval.pipeline import HybridRetriever, reciprocal_rank_fusion
from domain_rag.retrieval.qdrant_store import QdrantDenseStore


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


def test_qdrant_upsert_removes_stale_points_in_pages():
    from types import SimpleNamespace

    current = corpus()[0]
    current_point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, current.chunk_id))

    class ClientStub:
        def __init__(self):
            self.pages = [([SimpleNamespace(id=current_point_id), SimpleNamespace(id="stale-1")], "page-2"),
                          ([SimpleNamespace(id="stale-2")], None)]
            self.deleted = []
            self.upserted = []
            self.events = []

        def scroll(self, **_kwargs):
            return self.pages.pop(0)

        def delete(self, **kwargs):
            self.events.append("delete")
            self.deleted.extend(kwargs["points_selector"].points)

        def upsert(self, **kwargs):
            self.events.append("upsert")
            self.upserted.extend(kwargs["points"])

    class ModelStub:
        @staticmethod
        def PointIdsList(points):
            return SimpleNamespace(points=points)

        @staticmethod
        def PointStruct(**values):
            return SimpleNamespace(**values)

    class VectorStub:
        @staticmethod
        def tolist():
            return [0.1, 0.2]

    store = QdrantDenseStore.__new__(QdrantDenseStore)
    store._client = ClientStub()
    store._models = ModelStub
    store._encoder = SimpleNamespace(encode=lambda _texts, **_kwargs: [VectorStub()])
    store.collection = "chunks"
    store.upsert([current], batch_size=2)

    assert store._client.deleted == ["stale-1", "stale-2"]
    assert len(store._client.upserted) == 1
    assert store._client.events == ["upsert", "delete", "delete"]
