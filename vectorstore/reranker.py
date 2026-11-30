"""
Cross-encoder reranking stage.

A cross-encoder scores a (query, document) pair jointly and is far more accurate
than the bi-encoder similarity used in first-stage retrieval, but too slow to run
over the entire corpus, so it only re-scores a small candidate pool.

Set RERANK_ENABLED=false in .env to disable (returns first-stage order as-is).
"""
from __future__ import annotations

import logging
from functools import lru_cache

from config.settings import settings
from vectorstore.chroma_store import get_document_collection

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_cross_encoder():
    """Lazily load and cache the cross-encoder (downloads model on first use)."""
    from sentence_transformers import CrossEncoder

    logger.info("Loading reranker: %s", settings.rerank_model)
    return CrossEncoder(settings.rerank_model)


def fetch_docs_by_ids(ids: list[str]) -> dict[str, dict]:
    """Return {id: {"text":..., "metadata":...}} for the given chunk ids."""
    if not ids:
        return {}
    res = get_document_collection().get(ids=ids, include=["documents", "metadatas"])
    return {
        doc_id: {"text": res["documents"][i] or "", "metadata": res["metadatas"][i] or {}}
        for i, doc_id in enumerate(res["ids"])
    }


def rerank(query: str, candidate_ids: list[str], top_k: int | None = None) -> list[tuple[str, float, dict]]:
    """
    Rerank candidate ids against the query using a cross-encoder.
    Returns (id, relevance_score, metadata) best-first, length <= top_k.
    If reranking is disabled or fails, falls back to the first-stage order, scoring
    candidates by reciprocal rank so downstream code always has a usable score.
    """
    k = top_k or settings.rerank_top_k
    if not candidate_ids:
        return []

    docs = fetch_docs_by_ids(candidate_ids)
    ordered = [cid for cid in candidate_ids if cid in docs]

    def first_stage() -> list[tuple[str, float, dict]]:
        return [(cid, round(1.0 / (i + 1), 4), docs[cid]["metadata"]) for i, cid in enumerate(ordered[:k])]

    if not settings.rerank_enabled:
        return first_stage()

    try:
        model = _get_cross_encoder()
        scores = model.predict([(query, docs[cid]["text"]) for cid in ordered], show_progress_bar=False)
        ranked = sorted(zip(ordered, scores), key=lambda x: x[1], reverse=True)[:k]
        return [(cid, float(score), docs[cid]["metadata"]) for cid, score in ranked]
    except Exception as e:  # noqa: BLE001
        logger.warning("Reranking failed (%s); falling back to first-stage order.", e)
        return first_stage()
