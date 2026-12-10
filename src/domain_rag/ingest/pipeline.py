"""Extract text, split it into bounded chunks, and create leakage-safe splits."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    section: str
    page: int | None
    chunk_id: str
    text: str


def _doc_id(path: Path, stable_key: str | None = None) -> str:
    digest = hashlib.sha256()
    digest.update((stable_key or path.name).encode("utf-8"))
    digest.update(b"\0")
    digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def extract_document(path: str | Path) -> list[tuple[str, int | None, str]]:
    """Return (section, page, text) records from a PDF or HTML document."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".pdf":
        try:
            import fitz
        except ImportError as exc:
            raise RuntimeError("PDF support requires `pip install -e .[ingest]`") from exc
        with fitz.open(source) as pdf:
            return [(f"Page {i + 1}", i + 1, page.get_text("text").strip())
                    for i, page in enumerate(pdf) if page.get_text("text").strip()]
    if suffix in {".html", ".htm"}:
        try:
            from bs4 import BeautifulSoup
        except ImportError as exc:
            raise RuntimeError("HTML support requires `pip install -e .[ingest]`") from exc
        soup = BeautifulSoup(source.read_text(encoding="utf-8", errors="replace"), "html.parser")
        for node in soup(["script", "style", "noscript", "svg"]):
            node.decompose()
        records: list[tuple[str, int | None, str]] = []
        for heading in soup.find_all(["h1", "h2", "h3"]):
            section = re.sub(r"\s+", " ", heading.get_text(" ", strip=True)) or "Document"
            pieces: list[str] = []
            for sibling in heading.find_all_next():
                if sibling.name in {"h1", "h2", "h3"} and sibling is not heading:
                    break
                if sibling.name in {"p", "li", "blockquote", "pre"}:
                    text = sibling.get_text(" ", strip=True)
                    if text:
                        pieces.append(text)
            if pieces:
                records.append((section, None, "\n".join(pieces)))
        if not records:
            text = soup.get_text("\n", strip=True)
            if text:
                records.append((source.stem, None, text))
        return records
    raise ValueError(f"Unsupported document type: {suffix}")


def whitespace_tokenize(text: str) -> list[str]:
    """A dependency-free tokenizer for smoke use; production runs should configure a model tokenizer."""
    return re.findall(r"\S+", text)


def make_hf_tokenizer(name: str) -> tuple[Callable[[str], list[int]], Callable[[list[int]], str]]:
    """Load a Hugging Face tokenizer and return encode/decode functions."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Model tokenization requires `pip install -e .[ingest]`") from exc
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
    return (lambda text: tokenizer.encode(text, add_special_tokens=False),
            lambda ids: tokenizer.decode(ids, skip_special_tokens=True))


def chunk_records(
    records: Iterable[tuple[str, int | None, str]], doc_id: str,
    chunk_size: int, overlap: int,
    encode: Callable[[str], list] = whitespace_tokenize,
    decode: Callable[[list], str] | None = None,
) -> list[Chunk]:
    """Chunk extracted text by tokenizer units, with stable IDs and source metadata."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    result: list[Chunk] = []
    for section, page, text in records:
        tokens = encode(text)
        step = chunk_size - overlap
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            part = tokens[start:end]
            content = decode(part) if decode else " ".join(str(token) for token in part)
            content = content.strip()
            # Some tokenizer decoders normalize boundaries. Re-encode the text we
            # actually persist so no stored chunk can exceed the configured limit.
            while content and len(encode(content)) > chunk_size:
                end -= 1
                if end <= start:
                    raise ValueError("Tokenizer decode cannot be round-tripped within chunk_size")
                part = tokens[start:end]
                content = (decode(part) if decode else " ".join(str(token) for token in part)).strip()
            if not content:
                start = max(start + 1, end)
                continue
            ordinal = len(result)
            chunk_id = f"{doc_id}:{ordinal:06d}"
            result.append(Chunk(doc_id, section, page, chunk_id, content))
            next_start = start + step
            start = min(end, next_start)
    return result


def ingest_file(
    path: str | Path, chunk_size: int = 500, overlap: int = 75,
    encode: Callable[[str], list] = whitespace_tokenize,
    decode: Callable[[list], str] | None = None,
    stable_key: str | None = None,
) -> list[Chunk]:
    source = Path(path)
    return chunk_records(extract_document(source), _doc_id(source, stable_key), chunk_size, overlap, encode, decode)


def split_by_document(chunks: list[Chunk], train_fraction: float, seed: int = 42) -> tuple[list[Chunk], list[Chunk]]:
    """Deterministically assign whole documents to train or test."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    docs = sorted({c.doc_id for c in chunks}, key=lambda doc: hashlib.sha256(f"{seed}:{doc}".encode()).digest())
    if len(docs) < 2:
        raise ValueError("At least two documents are required for a document-level split")
    train_count = min(len(docs) - 1, max(1, round(len(docs) * train_fraction)))
    train_docs = set(docs[:train_count])
    return ([c for c in chunks if c.doc_id in train_docs], [c for c in chunks if c.doc_id not in train_docs])


def validate_eval_gold(eval_rows: list[dict], test_chunks: list[Chunk]) -> None:
    """Ensure every answerable frozen eval row points to a held-out chunk."""
    valid_ids = {chunk.chunk_id for chunk in test_chunks}
    for i, row in enumerate(eval_rows):
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"Eval row {i} must include a non-empty question")
        gold = row.get("gold_chunk_ids", [])
        if not isinstance(gold, list) or any(not isinstance(chunk_id, str) or not chunk_id.strip()
                                             for chunk_id in gold):
            raise ValueError(f"Eval row {i} gold_chunk_ids must be a list of non-empty chunk IDs")
        if row.get("unanswerable", False) and gold:
            raise ValueError(f"Unanswerable eval row {i} must not name gold chunks")
        if not row.get("unanswerable", False) and not gold:
            raise ValueError(f"Eval row {i} must include gold_chunk_ids or be unanswerable")
        missing = set(gold) - valid_ids
        if missing:
            raise ValueError(f"Eval row {i} references chunks outside the test split: {sorted(missing)}")


def write_jsonl(chunks: list[Chunk], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        for chunk in chunks:
            stream.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[Chunk]:
    """Read stored chunk records written by :func:`write_jsonl`."""
    with Path(path).open(encoding="utf-8") as stream:
        return [Chunk(**json.loads(line)) for line in stream if line.strip()]


def run_ingestion(config: dict, root: str | Path = ".") -> tuple[list[Chunk], list[Chunk]]:
    """Run configured ingestion over supported files and write train/test chunk JSONL."""
    base = Path(root)
    settings = config["ingest"]
    source_dir = base / settings["input_dir"]
    output_dir = base / settings["output_dir"]
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {source_dir}")
    files = sorted(p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".pdf", ".html", ".htm"})
    if len(files) < 2:
        raise ValueError("Ingestion requires at least two PDF or HTML documents for a leakage-safe split")
    tokenizer_name = settings.get("tokenizer_name")
    encode, decode = make_hf_tokenizer(tokenizer_name) if tokenizer_name else (whitespace_tokenize, None)
    chunks = [chunk for path in files for chunk in ingest_file(
        path, settings["chunk_size"], settings["chunk_overlap"], encode, decode,
        stable_key=path.relative_to(source_dir).as_posix(),
    )]
    if not chunks:
        raise ValueError(f"No text was extracted from documents in {source_dir}")
    train, test = split_by_document(chunks, settings["train_fraction"], config["project"]["seed"])
    write_jsonl(train, output_dir / "train_chunks.jsonl")
    write_jsonl(test, output_dir / "test_chunks.jsonl")
    return train, test
