import pytest

from domain_rag.config import load_config
from domain_rag.logging_config import configure_logging


def test_project_config_loads_and_has_required_module_settings():
    config = load_config("configs/pipeline.yaml")
    assert config["generation"]["load_in_4bit"] is True
    assert config["ingest"]["chunk_size"] == 500
    assert config["finetune"]["distractor_count"] in (2, 3)
    assert config["retrieval"]["rrf_k"] > 0


def test_config_rejects_non_hybrid_retrieval_mode(tmp_path):
    import yaml

    config = load_config("configs/pipeline.yaml")
    config["retrieval"]["mode"] = "vector_only_typo"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="retrieval.mode"):
        load_config(path)


def test_config_requires_qdrant_and_reranker_settings(tmp_path):
    import yaml

    config = load_config("configs/pipeline.yaml")
    del config["retrieval"]["reranker_model"]
    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="reranker_model"):
        load_config(path)


def test_logging_level_comes_from_configuration():
    config = load_config("configs/pipeline.yaml")
    config["project"]["log_level"] = "DEBUG"
    configure_logging(config)
    import logging
    assert logging.getLogger().level == logging.DEBUG
