"""
ChromaDB wrapper providing:
  - `get_document_collection()` -> the raw collection of paper/document chunks
  - `get_cache_store()`          -> a semantic cache of (standalone question -> answer)

Kept as two separate collections so cache entries never pollute document retrieval.
Both use cosine space; embeddings are L2-normalized by the factory.
"""
from __future__ import annotations

import json
import time
import uuid
from functools import lru_cache
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from config.settings import settings
from llm.llm_factory import get_embeddings

_COSINE = {"hnsw:space": "cosine"}


@lru_cache(maxsize=1)
def _client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_document_collection():
    return _client().get_or_create_collection(settings.chroma_collection, metadata=_COSINE)


def _strip_heavy(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop inline image bytes (the PNG stays on disk and is referenced by path)."""
    out = dict(payload)
    for key in ("plot",):
        if isinstance(out.get(key), dict):
            out[key] = {k: v for k, v in out[key].items() if k not in ("base64_png", "data_uri")}
    if isinstance(out.get("agent_outputs"), list):
        out["agent_outputs"] = [_strip_heavy(o) for o in out["agent_outputs"]]
    return out


class SemanticCache:
    """
    Semantic cache on a dedicated Chroma collection. The (standalone) question is the
    embedded document; the answer payload is JSON in metadata. Each entry records the
    data version it was computed against and is only served for that version.
    """

    def __init__(self) -> None:
        self._embeddings = get_embeddings()

    @property
    def _collection(self):
        # Resolved on every use: another process (CLI, second app worker) may have
        # recreated the collection, which would leave a cached handle dangling.
        return _client().get_or_create_collection(name=settings.chroma_cache_collection, metadata=_COSINE)

    def lookup(self, query: str, data_version: str) -> dict[str, Any] | None:
        if self._collection.count() == 0:
            return None

        query_embedding = self._embeddings.embed_query(query)
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=1,
            where={"data_version": data_version},
        )
        if not result["ids"] or not result["ids"][0]:
            return None

        similarity = 1.0 - float(result["distances"][0][0])  # cosine distance -> similarity
        if similarity < settings.cache_similarity_threshold:
            return None

        payload = json.loads(result["metadatas"][0][0]["payload"])
        payload["_cache_similarity"] = round(similarity, 4)
        payload["_cached_query"] = result["documents"][0][0]
        return payload

    def store(self, query: str, payload: dict[str, Any], data_version: str) -> None:
        embedding = self._embeddings.embed_query(query)
        self._collection.add(
            ids=[str(uuid.uuid4())],
            embeddings=[embedding],
            documents=[query],
            metadatas=[{
                "payload": json.dumps(_strip_heavy(payload), default=str),
                "data_version": data_version,
                "ts": time.time(),
            }],
        )

    def clear(self) -> None:
        """Delete all entries (the collection itself is kept so open handles stay valid)."""
        collection = self._collection
        while True:
            ids = collection.get(limit=1000, include=[])["ids"]
            if not ids:
                break
            collection.delete(ids=ids)


_cache_singleton: SemanticCache | None = None


def get_cache_store() -> SemanticCache:
    global _cache_singleton
    if _cache_singleton is None:
        _cache_singleton = SemanticCache()
    return _cache_singleton
