"""Uvicorn entry point; model and retrieval initialization happens once at startup."""

from api.app import create_app
from domain_rag.config import load_config
from domain_rag.logging_config import configure_logging

config = load_config("configs/pipeline.yaml")
configure_logging(config)
app = create_app(config, project_root=".")
