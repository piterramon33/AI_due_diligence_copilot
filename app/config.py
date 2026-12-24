"""Runtime settings, read from environment variables prefixed with DDC_ (plus DATABASE_URL)."""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic import BaseModel


class Settings(BaseModel):
    app_name: str = "Diligence Copilot"
    # Postgres DSN. When empty, an in-memory store is used (fine for dev and tests).
    database_url: str = ""
    # Guess: 50 MB covers most 10-Ks and decks; raise for scanned exhibits.
    max_upload_mb: int = 50
    # Guess: ~350 words ≈ 450-500 tokens, a common sweet spot for financial text retrieval.
    chunk_max_words: int = 350
    chunk_overlap_words: int = 50
    # Prefix table chunks with company, form, section and the preceding sentence (see chunker).
    table_context: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        return cls(
            database_url=env.get("DATABASE_URL", ""),
            max_upload_mb=int(env.get("DDC_MAX_UPLOAD_MB", cls.model_fields["max_upload_mb"].default)),
            chunk_max_words=int(env.get("DDC_CHUNK_MAX_WORDS", cls.model_fields["chunk_max_words"].default)),
            chunk_overlap_words=int(
                env.get("DDC_CHUNK_OVERLAP_WORDS", cls.model_fields["chunk_overlap_words"].default)
            ),
            table_context=env.get("DDC_TABLE_CONTEXT", "1").lower() not in {"0", "false", "no"},
        )


def load_dotenv(path: str = ".env") -> None:
    """Read KEY=value lines from .env into os.environ. Real env vars win.

    Minimal on purpose (no quotes spanning lines, no interpolation) so the app
    needs no extra dependency just to pick up GEMINI_API_KEY.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.readlines()
    except FileNotFoundError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()
