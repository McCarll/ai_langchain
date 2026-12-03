"""Factories for chat models and embeddings.

The production path is OpenAI (or any OpenAI-compatible gateway via
``OPENAI_BASE_URL``). ``HashingEmbeddings`` is a deterministic, dependency-free
lexical embedding used for offline evaluation, CI and demos without an API key.
"""

from __future__ import annotations

import hashlib
import math
import re
from itertools import pairwise

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from parking_bot.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# fmt: off
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or", "the", "to", "what",
    "when", "where", "which", "who", "will", "with", "you", "your",
})
# fmt: on


class ConfigurationError(RuntimeError):
    """Raised when required configuration (e.g. an API key) is missing."""


def _require_api_key(settings: Settings) -> SecretStr:
    if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value():
        raise ConfigurationError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or use EMBEDDING_PROVIDER=hashing for offline retrieval."
        )
    return settings.openai_api_key


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Build the chat model used by every LLM-backed graph node."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.chat_model,
        temperature=settings.temperature,
        api_key=_require_api_key(settings),
        base_url=settings.openai_base_url,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )


def create_embeddings(settings: Settings) -> Embeddings:
    """Build the embedding model configured by ``EMBEDDING_PROVIDER``."""
    if settings.embedding_provider == "hashing":
        return HashingEmbeddings(dim=settings.hashing_embedding_dim)

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=_require_api_key(settings),
        base_url=settings.openai_base_url,
        max_retries=settings.llm_max_retries,
    )


class HashingEmbeddings(Embeddings):
    """Feature-hashing bag-of-words embeddings (unigrams + bigrams, L2-normalised).

    Not semantic, but lexical overlap is enough to make offline retrieval metrics
    meaningful and fully reproducible.
    """

    def __init__(self, dim: int = 512) -> None:
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        words = [w for w in _TOKEN_RE.findall(text.lower()) if w not in _STOPWORDS]
        stems = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]
        bigrams = [f"{a}_{b}" for a, b in pairwise(stems)]
        return stems + bigrams

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in self._tokens(text):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            # Milvus rejects zero vectors under COSINE/IP; use a tiny constant vector.
            return [1.0 / math.sqrt(self.dim)] * self.dim
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
