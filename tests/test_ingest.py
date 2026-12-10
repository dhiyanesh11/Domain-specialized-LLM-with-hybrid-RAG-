from domain_rag.ingest.pipeline import (
    Chunk,
    chunk_records,
    ingest_file,
    run_ingestion,
    split_by_document,
    validate_eval_gold,
    whitespace_tokenize,
)


def _chunks():
    docs = [f"doc-{n}" for n in range(4)]
    records = [("Section A", 1, " ".join(f"token{i}" for i in range(23)))]
    return [c for doc in docs for c in chunk_records(records, doc, 8, 2)]


def test_chunks_have_metadata_unique_ids_and_respect_limit():
    chunks = _chunks()
    assert chunks
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.text and c.doc_id and c.section and c.page == 1 and c.chunk_id for c in chunks)
    assert all(len(whitespace_tokenize(c.text)) <= 8 for c in chunks)


def test_identical_files_with_distinct_names_get_distinct_document_ids(tmp_path):
    first = tmp_path / "first.html"
    second = tmp_path / "second.html"
    body = "<h1>Same</h1><p>Same source bytes in two files.</p>"
    first.write_text(body, encoding="utf-8")
    second.write_text(body, encoding="utf-8")
    chunks_a = ingest_file(first)
    chunks_b = ingest_file(second)
    assert chunks_a[0].doc_id != chunks_b[0].doc_id
    assert chunks_a[0].chunk_id != chunks_b[0].chunk_id


def test_decoded_text_is_rechecked_against_token_limit():
    encode = lambda text: text.split()
    decode = lambda tokens: " ".join(tokens) + " extra"
    chunks = chunk_records([("s", 1, "one two three four five six")], "doc", 4, 1, encode, decode)
    assert chunks
    assert all(len(encode(chunk.text)) <= 4 for chunk in chunks)


def test_document_split_has_no_leakage_and_is_deterministic():
    chunks = _chunks()
    train, test = split_by_document(chunks, 0.75, seed=7)
    assert {c.doc_id for c in train}.isdisjoint({c.doc_id for c in test})
    assert [c.chunk_id for c in train] == [c.chunk_id for c in split_by_document(chunks, 0.75, seed=7)[0]]


def test_eval_gold_must_resolve_to_test_chunk():
    test = [Chunk("d", "s", 1, "d:1", "body")]
    validate_eval_gold([{"question": "q", "gold_chunk_ids": ["d:1"]}], test)
    try:
        validate_eval_gold([{"question": "q", "gold_chunk_ids": ["missing"]}], test)
    except ValueError as exc:
        assert "outside the test split" in str(exc)
    else:
        raise AssertionError("Expected invalid gold reference to fail")


def test_eval_rows_require_questions_and_valid_gold_lists():
    test = [Chunk("d", "s", 1, "d:1", "body")]
    for row, message in [
        ({"question": " ", "gold_chunk_ids": ["d:1"]}, "non-empty question"),
        ({"question": "q", "gold_chunk_ids": "d:1"}, "list of non-empty chunk IDs"),
        ({"question": "q", "gold_chunk_ids": [""]}, "list of non-empty chunk IDs"),
        ({"question": "q", "gold_chunk_ids": ["d:1"], "unanswerable": True},
         "must not name gold chunks"),
    ]:
        try:
            validate_eval_gold([row], test)
        except ValueError as exc:
            assert message in str(exc)
        else:
            raise AssertionError(f"Expected invalid eval row to fail: {row}")


def test_run_ingestion_writes_separate_document_splits(tmp_path):
    from domain_rag.config import load_config
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    for name in ("a", "b", "c"):
        (raw / f"{name}.html").write_text(f"<h1>{name}</h1><p>Text for {name} document.</p>", encoding="utf-8")
    config = load_config("configs/pipeline.yaml")
    config["ingest"].update(input_dir="data/raw", output_dir="data/processed", chunk_size=4, chunk_overlap=1, tokenizer_name=None)
    train, test = run_ingestion(config, tmp_path)
    assert train and test
    assert (tmp_path / "data/processed/train_chunks.jsonl").exists()
    assert (tmp_path / "data/processed/test_chunks.jsonl").exists()
    assert {c.doc_id for c in train}.isdisjoint({c.doc_id for c in test})
