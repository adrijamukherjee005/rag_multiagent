"""
Memory layer:

1. `get_checkpointer()` - a LangGraph SqliteSaver: per-thread conversation state
   (messages) persists across turns and restarts and is used to resolve follow-ups.
2. Semantic answer cache (vectorstore/chroma_store.py) - checked BEFORE planning so a
   repeated or near-duplicate question is answered without re-running agents. Entries
   are tied to the data version, so re-ingestion invalidates them automatically.
"""
from __future__ import annotations

import logging
import sqlite3
from functools import lru_cache

from langgraph.checkpoint.sqlite import SqliteSaver

from config.settings import settings
from vectorstore.chroma_store import SemanticCache, get_cache_store

logger = logging.getLogger(__name__)

__all__ = ["get_checkpointer", "get_cache_store", "SemanticCache", "lookup_or_none", "store_result"]


@lru_cache(maxsize=1)
def get_checkpointer() -> SqliteSaver:
    conn = sqlite3.connect(settings.checkpoint_db_path, check_same_thread=False)
    return SqliteSaver(conn)


def lookup_or_none(query: str, data_version: str) -> dict | None:
    """Cached answer or None. The cache is an optimisation: any failure is a miss, never an error."""
    if not settings.cache_enabled:
        return None
    try:
        return get_cache_store().lookup(query, data_version)
    except Exception as e:  # noqa: BLE001
        logger.warning("Semantic cache lookup failed (%s); continuing without cache.", e)
        return None


def store_result(query: str, payload: dict, data_version: str) -> None:
    if not settings.cache_enabled:
        return
    try:
        get_cache_store().store(query, payload, data_version)
    except Exception as e:  # noqa: BLE001
        logger.warning("Semantic cache write failed: %s", e)
