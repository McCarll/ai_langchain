"""Customer conversations: server-issued, signed thread tokens and bounded rate limits.

The chat key (``X-Chat-Key``) is shared by every customer client, so it cannot tell
customers apart. A conversation is therefore addressed by a *thread token* that
only the server can mint: ``<id>.<tag>`` with a random 128-bit ``id`` and
``tag = HMAC-SHA256(secret, id)`` (128 bits, base64url). The graph, the checkpoint and
the database only ever see ``id``; the tag is checked on every request with a
constant-time comparison. Without the token a caller can neither guess nor forge
another customer's conversation, so it can neither read (and consume) its decision
notice nor drive its booking flow.

The signing secret is ``PIPELINE_THREAD_SECRET`` or, when unset, derived from
``ADMIN_API_KEY`` (HMAC with a fixed label, so the admin key itself is never used as
the MAC key). It never comes from the chat key: every customer client holds that.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable

from parking_bot.llm import ConfigurationError

from parking_pipeline.config import MIN_CHAT_KEY_LENGTH, PipelineSettings, secret_value

#: the public form of a conversation id (what ``POST /chat`` returns)
#: (minted ids are 22 characters; ``token_for`` also signs older/internal ids)
THREAD_TOKEN_PATTERN = r"^[A-Za-z0-9_-]{1,64}\.[A-Za-z0-9_-]{22}$"
_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_DERIVE_LABEL = b"parking-pipeline/thread-token/v1"
_ID_BYTES = 16
_TAG_CHARS = 22  # 16 bytes of the SHA-256 MAC, base64url without padding


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def thread_secret(settings: PipelineSettings) -> bytes:
    """The MAC key: ``PIPELINE_THREAD_SECRET`` or a derivation of ``ADMIN_API_KEY``."""
    explicit = secret_value(settings.pipeline_thread_secret)
    if explicit:
        if len(explicit) < MIN_CHAT_KEY_LENGTH:
            raise ConfigurationError(
                f"PIPELINE_THREAD_SECRET must have at least {MIN_CHAT_KEY_LENGTH} characters"
            )
        if explicit == secret_value(settings.pipeline_chat_key):
            raise ConfigurationError(
                "PIPELINE_THREAD_SECRET must differ from PIPELINE_CHAT_KEY (customers hold "
                "the chat key; with it they could forge conversation tokens)"
            )
        return explicit.encode()
    admin_key = secret_value(settings.admin_api_key)
    if not admin_key:
        raise ConfigurationError("set PIPELINE_THREAD_SECRET or ADMIN_API_KEY")
    return hmac.new(admin_key.encode(), _DERIVE_LABEL, hashlib.sha256).digest()


class ThreadTokens:
    """Mint and verify ``<id>.<tag>`` conversation tokens."""

    def __init__(self, secret: bytes) -> None:
        if not secret:
            raise ValueError("empty thread-token secret")
        self._secret = secret

    def _tag(self, thread_id: str) -> str:
        mac = hmac.new(self._secret, b"thread:" + thread_id.encode(), hashlib.sha256)
        return _b64(mac.digest())[:_TAG_CHARS]

    def mint(self) -> tuple[str, str]:
        """A new conversation: ``(token for the client, internal thread id)``."""
        thread_id = _b64(secrets.token_bytes(_ID_BYTES))
        return f"{thread_id}.{self._tag(thread_id)}", thread_id

    def token_for(self, thread_id: str) -> str:
        """The token of an existing internal id (tests, operator tooling)."""
        if not _ID_RE.fullmatch(thread_id):
            raise ValueError("invalid thread id")
        return f"{thread_id}.{self._tag(thread_id)}"

    def verify(self, token: str) -> str | None:
        """The internal thread id, or ``None`` if the token was not issued here."""
        thread_id, dot, tag = token.partition(".")
        if not dot or not _ID_RE.fullmatch(thread_id) or len(tag) != _TAG_CHARS:
            return None
        if not hmac.compare_digest(tag.encode(), self._tag(thread_id).encode()):
            return None
        return thread_id


class SlidingWindowLimiter:
    """At most ``per_min`` events per key in any 60 s window, with bounded memory.

    Keys idle for 60 s are dropped when the table exceeds ``max_keys``; if it is still
    full (that many keys active within one minute) a *new* key is refused (fail
    closed), so memory never grows beyond ``max_keys`` windows of ``per_min`` stamps.
    """

    def __init__(
        self, per_min: int, *, max_keys: int = 10_000, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.per_min = per_min
        self.max_keys = max_keys
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                if len(self._hits) >= self.max_keys:
                    self._hits = {k: v for k, v in self._hits.items() if v and now - v[-1] < 60}
                    if len(self._hits) >= self.max_keys:
                        return False
                hits = self._hits[key] = deque()
            while hits and now - hits[0] >= 60:
                hits.popleft()
            if len(hits) >= self.per_min:
                return False
            hits.append(now)
            return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._hits)
