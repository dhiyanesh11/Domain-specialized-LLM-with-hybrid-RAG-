"""Split generated answers into claims and check each against its cited evidence."""

from __future__ import annotations

import re
from typing import Any

from domain_rag.ingest.pipeline import Chunk

_CITATION = re.compile(r"\[([^\]]+)\]")
_ABSTENTION = re.compile(r"\b(insufficient evidence|cannot answer|not enough information|unknown)\b", re.IGNORECASE)


class NLIClaimVerifier:
    """Entailment verifier built on a 3-way natural-language-inference cross encoder."""

    def __init__(self, model_name: str, supported_fraction_threshold: float = 0.6,
                 entailment_threshold: float = 0.7, model: Any = None):
        if not 0 <= supported_fraction_threshold <= 1 or not 0 <= entailment_threshold <= 1:
            raise ValueError("Verification thresholds must be between zero and one")
        if model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError("NLI verification requires `pip install -e .[retrieval]`") from exc
            model = CrossEncoder(model_name, device="cpu")
        self.model = model
        self.supported_fraction_threshold = supported_fraction_threshold
        self.entailment_threshold = entailment_threshold
        id2label = getattr(getattr(getattr(model, "model", None), "config", None), "id2label", {}) or {}
        self.entailment_index = next(
            (int(index) for index, label in id2label.items() if "entail" in str(label).casefold()), 2
        )

    def _entailment_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        import numpy as np

        predictions = self.model.predict(pairs, apply_softmax=True, convert_to_numpy=True)
        values = np.asarray(predictions)
        if values.ndim == 1:
            return [float(value) for value in values]
        if values.shape[1] <= self.entailment_index:
            raise ValueError("NLI model output does not include the configured entailment label")
        return [float(value) for value in values[:, self.entailment_index]]

    def verify(self, answer: str, citation_ids: list[str], chunks: list[Chunk]) -> dict[str, Any]:
        evidence_by_id = {chunk.chunk_id: chunk.text for chunk in chunks}
        supplied = [chunk_id for chunk_id in citation_ids if chunk_id in evidence_by_id]
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", answer.strip()) if part.strip()]
        claims: list[dict[str, Any]] = []
        pending: list[tuple[int, str, list[str]]] = []
        for sentence in sentences:
            ids = [value for value in _CITATION.findall(sentence) if value in evidence_by_id]
            clean = _CITATION.sub("", sentence).strip()
            if not clean:
                continue
            if _ABSTENTION.search(clean):
                claims.append({"claim": clean, "citations": [], "supported": True, "entailment": 1.0})
                continue
            if not ids:
                ids = supplied
            if not ids:
                claims.append({"claim": clean, "citations": [], "supported": False, "entailment": 0.0})
                continue
            pending.append((len(claims), clean, ids))
            claims.append({"claim": clean, "citations": ids, "supported": False, "entailment": 0.0})

        # NLI models take the supporting premise first and the claim to verify second.
        # Check each sentence as well as the whole chunk: irrelevant neighboring sentences
        # can otherwise make a supported short claim look neutral to a small NLI model.
        pairs: list[tuple[str, str]] = []
        pair_groups: list[tuple[int, list[tuple[int, int]]]] = []
        for index, claim, ids in pending:
            ranges = []
            for chunk_id in ids:
                evidence = evidence_by_id[chunk_id]
                premises = list(dict.fromkeys([
                    evidence,
                    *(part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", evidence) if part.strip()),
                ]))
                start = len(pairs)
                pairs.extend((premise, claim) for premise in premises)
                ranges.append((start, len(pairs)))
            pair_groups.append((index, ranges))
        scores = self._entailment_scores(pairs) if pairs else []
        for index, ranges in pair_groups:
            evidence_scores = [max(scores[start:end], default=0.0) for start, end in ranges]
            best = max(evidence_scores, default=0.0)
            claims[index]["entailment"] = best
            claims[index]["supported"] = best >= self.entailment_threshold

        factual = [claim for claim in claims if not _ABSTENTION.search(claim["claim"])]
        supported = [claim for claim in factual if claim["supported"]]
        fraction = len(supported) / len(factual) if factual else 1.0
        abstained = not factual or fraction < self.supported_fraction_threshold
        if abstained:
            verified_answer = "Insufficient evidence to answer the question."
            verified_ids: list[str] = []
        else:
            accepted = [claim for claim in claims if claim["supported"]]
            verified_answer = " ".join(
                f"{claim['claim']} " + " ".join(f"[{chunk_id}]" for chunk_id in claim["citations"])
                for claim in accepted
            ).strip()
            verified_ids = list(dict.fromkeys(chunk_id for claim in accepted for chunk_id in claim["citations"]))
        return {"answer": verified_answer, "citations": verified_ids, "supported_fraction": fraction,
                "abstained": abstained, "claims": claims}
