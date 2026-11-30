"""
Hybrid retrieval: combines BM25 (lexical) + dense vector search (semantic), fuses the
two ranked lists with Reciprocal Rank Fusion (RRF), then reranks with a cross-encoder.

Why: vector search alone misses exact keyword matches (protein names, acronyms such as
DIAAS or HMEC), and BM25 alone misses synonyms/paraphrases. Fusion gets both.

`retrieve_with_papers()` additionally aggregates the reranked candidate pool by paper,
so the researcher gets the list of matching *papers* (title, authors, DOI) alongside
the chunks used as answer context.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from config.settings import settings
from llm.llm_factory import get_embeddings
from vectorstore.chroma_store import get_document_collection

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

# Cached BM25 index keyed by (collection count, data version).
_bm25_cache: tuple[tuple[int, str], BM25Okapi, list[str]] | None = None
_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics; a lightweight, language-agnostic tokenizer."""
    return _TOKEN_RE.findall((text or "").lower())


def _get_bm25_index(collection: Any) -> tuple[BM25Okapi | None, list[str]]:
    """Build (or reuse) a BM25 index over every chunk; rebuilt only when the data changes."""
    global _bm25_cache
    from ingestion.versioning import current_data_version

    count = collection.count()
    if count == 0:
        return None, []
    key = (count, current_data_version())
    if _bm25_cache is not None and _bm25_cache[0] == key:
        return _bm25_cache[1], _bm25_cache[2]

    logger.info("Building BM25 index over %d chunks...", count)
    data = collection.get(include=["documents"])
    bm25 = BM25Okapi([_tokenize(t or "") for t in data["documents"]])
    _bm25_cache = (key, bm25, data["ids"])
    return bm25, data["ids"]


def bm25_rank(query: str, top_n: int) -> list[str]:
    """Return up to `top_n` chunk ids ranked by BM25 relevance (best first)."""
    bm25, ordered_ids = _get_bm25_index(get_document_collection())
    if bm25 is None:
        return []
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [ordered_ids[i] for i in ranked[:top_n] if scores[i] > 0]


def vector_rank(query: str, top_n: int) -> list[str]:
    """Return up to `top_n` chunk ids ranked by dense vector similarity (best first)."""
    collection = get_document_collection()
    n = collection.count()
    if n == 0:
        return []
    emb = get_embeddings().embed_query(query)
    res = collection.query(query_embeddings=[emb], n_results=min(top_n, n), include=[])
    return res["ids"][0] if res and res["ids"] else []


def fuse_rrf(ranked_lists: list[list[str]], k: int | None = None) -> list[str]:
    """
    Reciprocal Rank Fusion: score(doc) = sum over lists of 1 / (k + rank).
    Higher fused score = more relevant across both lists. Returns ids best-first.
    """
    k = k if k is not None else settings.rrf_k
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


def hybrid_search(query: str, pool_size: int | None = None) -> list[str]:
    """Fuse BM25 + vector rankings into one ranked id list (vector only if HYBRID_SEARCH=false)."""
    pool = pool_size or settings.candidate_pool_size
    if not settings.hybrid_search:
        return vector_rank(query, pool)

    bm25_ids = bm25_rank(query, pool)
    vec_ids = vector_rank(query, pool)
    if not bm25_ids:
        return vec_ids
    if not vec_ids:
        return bm25_ids
    return fuse_rrf([vec_ids, bm25_ids])[:pool]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def aggregate_papers(ranked: list[tuple[str, float, dict]], max_papers: int) -> list[dict]:
    """Group reranked chunks by paper; a paper's relevance is its best chunk's score."""
    papers: dict[str, dict] = {}
    for _cid, score, meta in ranked:
        pid = meta.get("paper_id") or meta.get("source", "unknown")
        entry = papers.get(pid)
        section = meta.get("section") or ""
        if entry is None:
            papers[pid] = {
                "paper_id": pid,
                "title": meta.get("title") or meta.get("source", "unknown"),
                "authors": meta.get("authors", ""),
                "year": meta.get("year"),
                "journal": meta.get("journal", ""),
                "doi": meta.get("doi", ""),
                "url": meta.get("url", ""),
                "source": meta.get("source", ""),
                "relevance": round(_sigmoid(score) if settings.rerank_enabled else score, 4),
                "matched_sections": [section] if section else [],
                "matched_chunks": 1,
            }
        else:
            entry["matched_chunks"] += 1
            if section and section not in entry["matched_sections"] and len(entry["matched_sections"]) < 4:
                entry["matched_sections"].append(section)
    return sorted(papers.values(), key=lambda p: p["relevance"], reverse=True)[:max_papers]


def retrieve_with_papers(
    query: str, k: int | None = None, max_papers: int | None = None
) -> tuple[list[tuple[Document, float]], list[dict]]:
    """
    Full retrieval pipeline: hybrid first stage -> cross-encoder rerank of the pool.
    Returns (top-k (Document, score) pairs for answer context, matching papers best-first).
    """
    from vectorstore.reranker import fetch_docs_by_ids, rerank

    k = k or settings.rag_top_k
    pool = max(settings.candidate_pool_size, k)
    candidate_ids = hybrid_search(query, pool_size=pool)
    if not candidate_ids:
        return [], []

    ranked = rerank(query, candidate_ids, top_k=len(candidate_ids))
    papers = aggregate_papers(ranked, max_papers or settings.max_papers)

    final = ranked[:k]
    docs = fetch_docs_by_ids([cid for cid, _, _ in final])
    results: list[tuple[Document, float]] = []
    for cid, score, _ in final:
        info = docs.get(cid)
        if not info:
            continue
        doc = Document(page_content=info["text"], metadata={**info["metadata"], "chunk_id": cid})
        doc.metadata["retrieval_score"] = score
        results.append((doc, score))
    return results, papers


def retrieve(query: str, k: int | None = None) -> list[tuple[Document, float]]:
    """Backwards-compatible: just the top-k (Document, score) pairs."""
    return retrieve_with_papers(query, k)[0]
