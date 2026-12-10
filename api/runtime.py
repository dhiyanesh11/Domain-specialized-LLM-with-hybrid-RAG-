"""Uvicorn entry point; model and retrieval initialization happens once at startup."""

from api.app import create_app
from domain_rag.config import load_config

app = create_app(load_config("configs/pipeline.yaml"), project_root=".")
