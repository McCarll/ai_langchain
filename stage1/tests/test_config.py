from pathlib import Path

import pytest
from pydantic import ValidationError

from parking_bot.config import Settings, get_settings


def test_defaults_are_sane():
    settings = Settings(_env_file=None)
    assert settings.chat_model == "gpt-4o-mini"
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.retriever_k == 4
    assert settings.uses_milvus_lite
    assert settings.static_docs_dir.name == "static"
    assert settings.seed_sql_path.is_file()


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("CHAT_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("VECTOR_DB_URI", "http://milvus:19530")
    monkeypatch.setenv("RETRIEVER_K", "6")
    monkeypatch.setenv("PII_ALLOW_LIST", '["+1-555-0100"]')
    settings = Settings(_env_file=None)
    assert settings.chat_model == "gpt-4.1-mini"
    assert settings.retriever_k == 6
    assert not settings.uses_milvus_lite
    assert settings.pii_allow_list == ["+1-555-0100"]


def test_secret_is_not_leaked_in_repr(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    settings = Settings(_env_file=None)
    assert "sk-test-secret" not in repr(settings)
    assert settings.openai_api_key.get_secret_value() == "sk-test-secret"


@pytest.mark.parametrize(("size", "overlap"), [(200, 200), (300, 500)])
def test_chunk_overlap_must_be_smaller_than_chunk(size, overlap):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=size, chunk_overlap=overlap)


def test_ensure_local_dirs_creates_parents(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        milvus_uri=str(tmp_path / "a" / "milvus.db"),
        database_url=f"sqlite:///{tmp_path / 'b' / 'parking.db'}",
        checkpoint_db_path=str(tmp_path / "c" / "cp.db"),
    )
    settings.ensure_local_dirs()
    assert all((tmp_path / d).is_dir() for d in "abc")


def test_get_settings_is_cached():
    assert get_settings() is get_settings()
