"""Streamlit comparison dashboard for saved evaluation runs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Domain RAG evaluation", layout="wide")
st.title("Domain RAG system comparison")
results_dir = Path(os.environ.get("EVALUATION_DIR", "outputs/evaluation"))
summary_path = results_dir / "summary.json"
if not summary_path.exists():
    st.info(f"No evaluation results found in `{results_dir}`. Run the evaluation harness first.")
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))
metric_rows = [{"system": name, **details["metrics"]} for name, details in summary["systems"].items()]
st.subheader("System metrics")
st.dataframe(pd.DataFrame(metric_rows).set_index("system"), use_container_width=True)

st.subheader("Per-question drill-down")
system = st.selectbox("System", list(summary["systems"]))
run = json.loads((results_dir / summary["systems"][system]["results_file"]).read_text(encoding="utf-8"))
rows = run["results"]
if rows:
    selected = st.selectbox("Question", rows, format_func=lambda row: f"{row['question_id']}: {row['question']}")
    st.write("**Answer**")
    st.write(selected["answer"])
    st.write("**Citations and retrieval**")
    st.json({"citations": selected["citations"], "retrieved_chunk_ids": selected["retrieved_chunk_ids"]})
    st.json({key: selected[key] for key in ("answer_correctness", "faithfulness", "recall_at_k",
                                            "citation_precision", "citation_recall", "abstention_accuracy",
                                            "latency_ms", "peak_vram_gb")})
else:
    st.warning("This run has no question-level results.")
