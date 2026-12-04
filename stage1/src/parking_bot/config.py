"""Application settings loaded from environment variables / ``.env``.

All runtime knobs live here so that every other module receives an explicit
``Settings`` instance (dependency injection) instead of reading the environment.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Source checkout (editable install): <stage1>/src/parking_bot/config.py -> <stage1>.
# Non-editable installs (Docker) set DATA_DIR / VECTOR_DB_URI / DATABASE_URL explicitly.
STAGE1_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = STAGE1_ROOT / "data"
DEFAULT_VAR_DIR = STAGE1_ROOT / "var"


class Settings(BaseSettings):
    """Typed configuration for the parking chatbot."""

    model_config = SettingsConfigDict(
        # stage1/.env first, then ./.env (later files win), so running a script from the
        # repository root still picks up the stage1 configuration.
        env_file=(STAGE1_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # --- LLM ---------------------------------------------------------------
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = Field(
        default=None,
        description="Optional OpenAI-compatible endpoint (e.g. an enterprise gateway).",
    )
    chat_model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_s: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)

    # --- Embeddings --------------------------------------------------------
    embedding_provider: Literal["openai", "hashing"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    hashing_embedding_dim: int = Field(default=512, ge=16)

    # --- Vector store (Milvus) ----------------------------------------------
    # NB: env names are VECTOR_DB_* on purpose - pymilvus itself reads MILVUS_URI from the
    # environment and rejects non-http values, which breaks Milvus Lite file paths.
    milvus_uri: str = Field(
        default=str(DEFAULT_VAR_DIR / "milvus_lite.db"),
        validation_alias="VECTOR_DB_URI",
        description="Local file path => Milvus Lite; http(s)://host:19530 => Milvus server.",
    )
    milvus_token: SecretStr | None = Field(default=None, validation_alias="VECTOR_DB_TOKEN")
    milvus_collection: str = "parking_knowledge"
    retriever_k: int = Field(default=4, ge=1, le=20)
    chunk_size: int = Field(default=500, ge=100)
    chunk_overlap: int = Field(default=50, ge=0)

    # --- SQL -----------------------------------------------------------------
    database_url: str = f"sqlite:///{DEFAULT_VAR_DIR / 'parking.db'}"
    checkpoint_db_path: str = str(DEFAULT_VAR_DIR / "checkpoints.db")

    # --- Data ------------------------------------------------------------------
    data_dir: Path = DEFAULT_DATA_DIR

    # --- Guardrails ------------------------------------------------------------
    guardrails_backend: Literal["presidio", "regex"] = "presidio"
    spacy_model: str = "en_core_web_sm"
    pii_score_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    guardrails_llm_check: bool = Field(
        default=False, description="Add an LLM judge on top of the rule-based injection check."
    )
    pii_allow_list: list[str] = Field(
        default_factory=lambda: [
            "+1-555-0100",
            "info@citypark-central.example",
            "CityPark Central",
            "CityPark",
            "Northbridge",
            "Harbour Street",
        ],
        description="Public contacts / brand terms that must never be masked (JSON list in env).",
    )

    # --- Business rules ----------------------------------------------------------
    timezone: str = "Europe/Berlin"
    max_reservation_days: int = Field(default=14, ge=1)
    min_reservation_minutes: int = Field(default=30, ge=1)
    max_active_reservations_per_thread: int = Field(
        default=3, ge=1, description="Pending/approved future bookings one conversation may hold."
    )
    availability_window_minutes: int = Field(
        default=60, ge=15, description="Window checked when the user asks about 'now'."
    )
    seed_demo_reservations: bool = Field(
        default=True, description="Re-place the demo bookings relative to today on start."
    )
    history_window: int = Field(default=20, ge=2, description="Messages passed to the LLM.")
    max_tool_rounds: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def static_docs_dir(self) -> Path:
        return self.data_dir / "static"

    @property
    def seed_sql_path(self) -> Path:
        return self.data_dir / "seed.sql"

    @property
    def uses_milvus_lite(self) -> bool:
        return not self.milvus_uri.startswith(("http://", "https://", "tcp://"))

    def ensure_local_dirs(self) -> None:
        """Create parent directories for local files (SQLite, Milvus Lite)."""
        paths = [Path(self.checkpoint_db_path)]
        if self.uses_milvus_lite:
            paths.append(Path(self.milvus_uri))
        if self.database_url.startswith("sqlite:///"):
            db_path = self.database_url.removeprefix("sqlite:///")
            if db_path and db_path != ":memory:":
                paths.append(Path(db_path))
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (tests construct ``Settings`` directly)."""
    return Settings()
