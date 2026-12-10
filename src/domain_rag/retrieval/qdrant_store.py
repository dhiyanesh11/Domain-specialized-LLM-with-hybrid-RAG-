"""Qdrant vector index with SentenceTransformers embeddings."""

from __future__ import annotations

import hashlib
import uuid

from domain_rag.ingest.pipeline import Chunk


class QdrantDenseStore:
    def __init__(self, url: str, collection: str, embedding_model: str):
        try:
            from qdrant_client import QdrantClient, models
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Dense retrieval requires `pip install -e .[retrieval]`") from exc
        self._models = models
        self._client = QdrantClient(url=url)
        self.collection = collection
        self._encoder = SentenceTransformer(embedding_model, device="cpu")
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self._client.collection_exists(self.collection):
            return
        dimension = self._encoder.get_sentence_embedding_dimension()
        self._client.create_collection(
            collection_name=self.collection,
            vectors_config=self._models.VectorParams(size=dimension, distance=self._models.Distance.COSINE),
        )

    def upsert(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Qdrant upsert received duplicate chunk IDs")
        point_ids = {str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id)) for chunk_id in chunk_ids}
        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset:offset + batch_size]
            vectors = self._encoder.encode([chunk.text for chunk in batch], normalize_embeddings=True)
            points = [
                self._models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                    vector=vector.tolist(),
                    payload={"chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id,
                             "section": chunk.section, "page": chunk.page, "text": chunk.text},
                )
                for chunk, vector in zip(batch, vectors, strict=True)
            ]
            self._client.upsert(collection_name=self.collection, points=points, wait=True)
        self._remove_stale_points(point_ids, batch_size)

    def _remove_stale_points(self, current_ids: set[str], batch_size: int) -> None:
        """Remove points left behind when the prepared corpus changes."""
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self.collection, limit=batch_size, with_payload=False,
                with_vectors=False, offset=offset,
            )
            stale_ids = [point.id for point in points if str(point.id) not in current_ids]
            if stale_ids:
                self._client.delete(
                    collection_name=self.collection,
                    points_selector=self._models.PointIdsList(points=stale_ids),
                    wait=True,
                )
            if offset is None:
                break

    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        vector = self._encoder.encode(query, normalize_embeddings=True).tolist()
        response = self._client.query_points(collection_name=self.collection, query=vector, limit=k)
        results = []
        for point in response.points:
            payload = point.payload or {}
            chunk = Chunk(payload["doc_id"], payload["section"], payload.get("page"),
                          payload["chunk_id"], payload["text"])
            results.append((chunk, float(point.score or 0.0)))
        return results


def corpus_fingerprint(chunks: list[Chunk]) -> str:
    """Stable digest for identifying which corpus populated a collection."""
    digest = hashlib.sha256()
    for chunk in sorted(chunks, key=lambda item: item.chunk_id):
        digest.update(chunk.chunk_id.encode())
        digest.update(b"\0")
        digest.update(chunk.text.encode())
        digest.update(b"\n")
    return digest.hexdigest()
