"""
Research-paper RAG agent: hybrid retrieval + reranking over the paper library, then a
grounded answer with numbered citations, plus the list of matching papers.
"""
from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import settings
from llm.llm_factory import get_chat_llm
from utils.text import strip_reference_markers
from vectorstore.hybrid_retriever import retrieve_with_papers

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT = """You are a research assistant for food scientists working on plant and animal
proteins, food functionality and sustainable food.

Answer the question using ONLY the numbered excerpts from research papers.
- Cite every factual sentence with the excerpt number(s) it comes from, like [1] or [2][4].
- Prefer concrete findings: materials, processing conditions, measured effects, numbers.
- If the excerpts do not contain the answer, say so plainly and state what is missing.
  Never use outside knowledge and never invent citations.
- Be concise: a short paragraph or a few bullet points.
"""


def _excerpt_label(meta: dict) -> str:
    title = meta.get("title") or meta.get("source", "unknown")
    year = f" ({meta['year']})" if meta.get("year") else ""
    section = meta.get("section") or ""
    return f"{title}{year}" + (f", {section}" if section else "")


def run_rag_agent(query: str, top_k: int | None = None) -> dict:
    results, papers = retrieve_with_papers(query, k=top_k or settings.rag_top_k)
    out = answer_from_retrieved_context(query, results)
    out["papers"] = papers
    return out


def answer_from_retrieved_context(query: str, results: list[tuple[Document, float]]) -> dict:
    """Generate an answer from already retrieved documents."""
    if not results:
        return {
            "answer": "I couldn't find any relevant content in the paper library. "
                      "Add papers with `python -m data_sources.europe_pmc` or drop PDFs into "
                      "data/documents and run `python -m ingestion.document_ingest`.",
            "sources": [], "contexts": [], "sector": "rag",
        }

    blocks, sources, contexts = [], [], []
    for i, (doc, score) in enumerate(results, start=1):
        meta = doc.metadata
        # The stored chunk starts with "title\n[section]\n"; the label already carries both.
        body = doc.page_content.split("\n", 2)[2] if doc.page_content.startswith(meta.get("title", "\0")) else doc.page_content
        body = strip_reference_markers(body)
        blocks.append(f"[{i}] {_excerpt_label(meta)}\n{body}")
        contexts.append(body)
        sources.append({
            "n": i,
            "source": meta.get("source", "unknown"),
            "paper_id": meta.get("paper_id"),
            "title": meta.get("title"),
            "year": meta.get("year"),
            "doi": meta.get("doi"),
            "url": meta.get("url"),
            "section": meta.get("section"),
            "location": meta.get("page") or meta.get("slide") or meta.get("section") or "",
            "type": meta.get("type"),
            "relevance_score": round(float(score), 4),
        })

    llm = get_chat_llm()
    messages = [
        SystemMessage(content=RAG_SYSTEM_PROMPT),
        HumanMessage(content="EXCERPTS:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQUESTION: {query}"),
    ]
    response = llm.invoke(messages)
    return {"answer": str(response.content).strip(), "sources": sources, "contexts": contexts, "sector": "rag"}
