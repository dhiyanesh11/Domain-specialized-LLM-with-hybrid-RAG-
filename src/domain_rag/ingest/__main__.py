"""Run ingestion using the project YAML configuration."""

import argparse

from domain_rag.config import load_config
from domain_rag.ingest.pipeline import run_ingestion
from domain_rag.logging_config import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and chunk source documents")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--root", default=".", help="Project root containing data/ and configs/")
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config)
    train, test = run_ingestion(config, args.root)
    print(f"Wrote {len(train)} train chunks and {len(test)} held-out chunks.")


if __name__ == "__main__":
    main()
