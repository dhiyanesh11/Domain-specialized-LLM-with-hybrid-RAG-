import re
import sys
from types import SimpleNamespace

from domain_rag.ingest.pipeline import Chunk
from domain_rag.verify.nli import NLIClaimVerifier


class EntailmentStub:
    def predict(self, pairs, apply_softmax=True, convert_to_numpy=True):
        result = []
        for evidence, claim in pairs:
            claim_words = set(re.findall(r"\w+", claim.casefold())) - {"the", "is", "a", "an", "it", "was"}
            evidence_words = set(re.findall(r"\w+", evidence.casefold()))
            score = 0.96 if claim_words <= evidence_words else 0.01
            result.append([0.02, 0.02, score])
        return result


def verifier(threshold=0.6):
    return NLIClaimVerifier("unused", threshold, 0.7, model=EntailmentStub())


def test_claim_copied_from_chunk_is_supported():
    chunk = Chunk("doc", "spec", 1, "doc:1", "The device pressure limit is 12 bar.")
    result = verifier().verify("The device pressure limit is 12 bar. [doc:1]", ["doc:1"], [chunk])
    assert result["claims"][0]["supported"]
    assert not result["abstained"]
    assert result["citations"] == ["doc:1"]


def test_changed_number_is_unsupported_and_answer_abstains():
    chunk = Chunk("doc", "spec", 1, "doc:1", "The device pressure limit is 12 bar.")
    result = verifier().verify("The device pressure limit is 20 bar. [doc:1]", ["doc:1"], [chunk])
    assert not result["claims"][0]["supported"]
    assert result["abstained"]
    assert result["answer"].startswith("Insufficient evidence")


def test_changed_date_is_unsupported():
    chunk = Chunk("doc", "spec", 1, "doc:1", "The device was released on March 12 2024.")
    result = verifier().verify("The device was released on March 12 2025. [doc:1]", ["doc:1"], [chunk])
    assert not result["claims"][0]["supported"]


def test_supported_sentence_survives_unrelated_text_in_same_chunk():
    class SentenceOnlyNLI:
        def predict(self, pairs, apply_softmax=True, convert_to_numpy=True):
            return [[0.01, 0.01, 0.98 if premise == "The valve opens at four bar." else 0.01]
                    for premise, _hypothesis in pairs]

    chunk = Chunk("doc", "spec", 1, "doc:1",
                  "The valve opens at four bar. The warranty lasts for two years.")
    result = NLIClaimVerifier("unused", 0.6, 0.7, model=SentenceOnlyNLI()).verify(
        "The valve opens at four bar. [doc:1]", ["doc:1"], [chunk]
    )
    assert not result["abstained"]
    assert result["citations"] == ["doc:1"]


def test_unanswerable_response_abstains():
    result = verifier().verify("Insufficient evidence to answer the question.", [], [])
    assert result["abstained"]
    assert result["citations"] == []


def test_unrelated_citation_is_unsupported():
    claim = Chunk("a", "spec", 1, "a:1", "Maximum pressure is 12 bar.")
    unrelated = Chunk("b", "warranty", 1, "b:1", "The warranty lasts for two years.")
    result = verifier().verify("Maximum pressure is 12 bar. [b:1]", ["b:1"], [claim, unrelated])
    assert not result["claims"][0]["supported"]


def test_verifier_constructs_cross_encoder_when_not_injected(monkeypatch):
    constructed = []

    class CrossEncoderStub(EntailmentStub):
        def __init__(self, model_name, device):
            constructed.append((model_name, device))
            self.model = SimpleNamespace(config=SimpleNamespace(id2label={0: "contradiction", 1: "neutral",
                                                                          2: "entailment"}))

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=CrossEncoderStub))
    instance = NLIClaimVerifier("test-nli-model")
    assert constructed == [("test-nli-model", "cpu")]
    assert instance.model is not None
