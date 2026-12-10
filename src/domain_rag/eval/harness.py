"""Evaluate four RAG system variants against one frozen set of question IDs."""

from __future__ import annotations

import json
import re
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REQUIRED_SYSTEMS = ("base_model", "rag_only", "ft_only", "hybrid")


def load_frozen_set(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read the existing frozen evaluation JSONL without modifying it."""
    if limit is not None and limit < 1:
        raise ValueError("Evaluation sample limit must be positive")
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if limit is not None:
        rows = rows[:limit]
    ids = [row.get("question_id", row.get("id")) for row in rows]
    if any(value is None for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Each eval row needs a unique question_id (or id)")
    return rows


def audit_retrieval_recall(rows: Sequence[dict[str, Any]], retriever: Any, k: int = 10) -> dict[str, float]:
    """Require hybrid reranking Recall@K to match or beat both single retrievers."""
    if k < 1:
        raise ValueError("k must be positive")
    answerable = [row for row in rows if not row.get("unanswerable", False) and row.get("gold_chunk_ids")]
    if not answerable:
        raise ValueError("Retrieval recall requires answerable eval rows with gold_chunk_ids")
    scores = {}
    for mode in ("bm25", "dense", "hybrid_rerank"):
        per_question = []
        for row in answerable:
            gold = set(_ids(row["gold_chunk_ids"]))
            results = retriever.retrieve(row["question"], k=k, mode=mode)
            found = {chunk.chunk_id for chunk, _ in results[:k]}
            per_question.append(len(gold & found) / len(gold))
        scores[mode] = statistics.fmean(per_question)
    baseline = max(scores["bm25"], scores["dense"])
    if scores["hybrid_rerank"] + 1e-12 < baseline:
        raise AssertionError(
            "hybrid_rerank Recall@K must be at least BM25 and dense; "
            f"got hybrid_rerank={scores['hybrid_rerank']:.4f}, "
            f"bm25={scores['bm25']:.4f}, dense={scores['dense']:.4f} at K={k}"
        )
    return scores


def _ids(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    return [value if isinstance(value, str) else value.get("chunk_id", "")
            for value in items if isinstance(value, (str, dict))]


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lo, hi = int(position), min(int(position) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def _default_answer_score(gold: str, answer: str) -> float:
    """Conservative normalized exact match; pass a stronger judge for semantic scoring."""
    normalize = lambda text: re.sub(r"\W+", " ", text.casefold()).strip()
    expected, actual = normalize(gold), normalize(answer)
    return float(bool(expected) and (expected == actual or expected in actual))


def _current_peak_vram_gb() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / (1024 ** 3)


def run_evaluation(
    rows: Sequence[dict[str, Any]],
    systems: Mapping[str, Callable[[dict[str, Any]], dict[str, Any]]],
    output_dir: str | Path,
    recall_k: int = 10,
    answer_judge: Callable[[dict[str, Any], dict[str, Any]], float] | None = None,
    faithfulness_judge: Callable[[dict[str, Any], dict[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Run all systems on identical questions and write per-system plus comparison results."""
    missing = set(REQUIRED_SYSTEMS) - set(systems)
    if missing:
        raise ValueError(f"Missing required systems: {', '.join(sorted(missing))}")
    if recall_k < 1:
        raise ValueError("recall_k must be positive")
    question_ids = [row.get("question_id", row.get("id")) for row in rows]
    if any(value is None for value in question_ids) or len(question_ids) != len(set(question_ids)):
        raise ValueError("Each eval row needs a unique question_id (or id)")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"question_ids": question_ids, "systems": {}}
    for name in REQUIRED_SYSTEMS:
        run = systems[name]
        per_question = []
        latencies: list[float] = []
        peak_vram: float | None = None
        for row in rows:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except ImportError:
                pass
            start = time.perf_counter()
            result = run(row)
            latency = (time.perf_counter() - start) * 1000
            latencies.append(latency)
            vram = result.get("peak_vram_gb", _current_peak_vram_gb())
            if vram is not None:
                peak_vram = max(peak_vram or 0.0, float(vram))

            predicted = _ids(result.get("citations", []))
            retrieved = _ids(result.get("retrieved_chunk_ids", result.get("retrieved", [])))
            gold_ids = _ids(row.get("gold_chunk_ids", []))
            correct_citations = set(predicted) & set(gold_ids)
            unanswerable = bool(row.get("unanswerable", False))
            abstained = bool(result.get("abstained", re.search(
                r"\b(insufficient evidence|cannot answer|not enough information)\b",
                str(result.get("answer", "")), re.IGNORECASE,
            )))
            ranked_hits = [i for i, chunk_id in enumerate(retrieved[:recall_k], start=1) if chunk_id in gold_ids]
            per_question.append({
                "question_id": row.get("question_id", row.get("id")),
                "question": row.get("question", ""),
                "answer": result.get("answer", ""),
                "citations": predicted,
                "retrieved_chunk_ids": retrieved,
                "answer_correctness": (float(answer_judge(row, result)) if answer_judge
                                       else _default_answer_score(row.get("gold_answer", ""), str(result.get("answer", "")))),
                "faithfulness": (float(faithfulness_judge(row, result)) if faithfulness_judge
                                 else result.get("faithfulness")),
                "recall_at_k": (len(set(retrieved[:recall_k]) & set(gold_ids)) / len(gold_ids)
                                if gold_ids else None),
                "reciprocal_rank": 1 / ranked_hits[0] if ranked_hits else (0.0 if gold_ids else None),
                "citation_precision": len(correct_citations) / len(set(predicted)) if predicted else 0.0,
                "citation_recall": len(correct_citations) / len(set(gold_ids)) if gold_ids else None,
                "abstention_accuracy": float(abstained == unanswerable),
                "latency_ms": latency,
                "peak_vram_gb": vram,
            })

        def mean(key: str, items: list[dict[str, Any]] = per_question) -> float | None:
            vals = [float(item[key]) for item in items if item[key] is not None]
            return statistics.fmean(vals) if vals else None

        system_summary = {
            "answer_correctness": mean("answer_correctness"), "recall_at_k": mean("recall_at_k"),
            "mrr": mean("reciprocal_rank"), "faithfulness": mean("faithfulness"),
            "citation_precision": mean("citation_precision"), "citation_recall": mean("citation_recall"),
            "abstention_accuracy": mean("abstention_accuracy"),
            "p50_latency_ms": _percentile(latencies, 0.50), "p95_latency_ms": _percentile(latencies, 0.95),
            "peak_vram_gb": peak_vram,
        }
        result_file = destination / f"results_{name}.json"
        result_file.write_text(json.dumps({"system": name, "metrics": system_summary,
                                           "results": per_question}, indent=2), encoding="utf-8")
        summary["systems"][name] = {"metrics": system_summary, "results_file": result_file.name}

    summary_path = destination / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
