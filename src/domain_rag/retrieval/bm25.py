"""Small dependency-free BM25 index for local corpora."""

from __future__ import annotations

import math
import re
from collections import Counter

from domain_rag.ingest.pipeline import Chunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.casefold())


class BM25Index:
    """Okapi BM25 over in-memory chunks; rebuild from the processed JSONL at startup."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("BM25 needs at least one chunk")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tokens = [tokenize(chunk.text) for chunk in chunks]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.avg_length = sum(self.lengths) / len(self.lengths) or 1.0
        self.term_freqs = [Counter(tokens) for tokens in self.tokens]
        self.doc_freqs = Counter(term for freqs in self.term_freqs for term in freqs)

    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        if k < 1:
            raise ValueError("k must be positive")
        terms = tokenize(query)
        if not terms:
            return []
        n = len(self.chunks)
        scores: list[tuple[int, float]] = []
        for i, freqs in enumerate(self.term_freqs):
            score = 0.0
            for term in terms:
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                df = self.doc_freqs[term]
                idf = math.log1p((n - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                score += idf * tf * (self.k1 + 1) / denom
            if score > 0:
                scores.append((i, score))
        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        return [(self.chunks[i], score) for i, score in scores[:k]]
