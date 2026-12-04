import math

import pytest
from pydantic import SecretStr

from parking_bot.config import Settings
from parking_bot.llm import (
    ConfigurationError,
    HashingEmbeddings,
    create_chat_model,
    create_embeddings,
)


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hashing_embeddings_are_deterministic_and_normalised():
    emb = HashingEmbeddings(dim=128)
    first, second = emb.embed_documents(["EV charging on level G"] * 2)
    assert first == second
    assert len(first) == 128
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0, rel_tol=1e-9)


def test_hashing_embeddings_capture_lexical_similarity():
    emb = HashingEmbeddings(dim=512)
    query = emb.embed_query("Can I pay with cash?")
    close = emb.embed_query("Payment with cash at the pay stations")
    far = emb.embed_query("Tram line 7 stops at Harbour Street")
    assert _cos(query, close) > _cos(query, far)


def test_hashing_embeddings_handle_empty_text_and_bad_dim():
    vector = HashingEmbeddings(dim=16).embed_query("")
    assert any(vector)  # never a zero vector (Milvus COSINE rejects them)
    with pytest.raises(ValueError):
        HashingEmbeddings(dim=4)


def test_create_embeddings_hashing_needs_no_key():
    emb = create_embeddings(Settings(_env_file=None, embedding_provider="hashing"))
    assert isinstance(emb, HashingEmbeddings)


def test_openai_factories_require_api_key():
    settings = Settings(_env_file=None, openai_api_key=None)
    with pytest.raises(ConfigurationError):
        create_chat_model(settings)
    with pytest.raises(ConfigurationError):
        create_embeddings(settings)


def test_create_chat_model_uses_configured_model():
    from langchain_openai import ChatOpenAI

    settings = Settings(
        _env_file=None, openai_api_key=SecretStr("sk-test"), chat_model="gpt-4o", temperature=0.2
    )
    model = create_chat_model(settings)
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "gpt-4o"
    assert model.temperature == 0.2
