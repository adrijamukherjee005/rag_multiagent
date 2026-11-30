"""Fast retrieval benchmark (no LLM): does the expected paper appear among the matching papers
and the answer-context excerpts? Reports hit rate@k and mean reciprocal rank (MRR).

    python -m evaluation.retrieval_eval
    python -m evaluation.retrieval_eval --no-rerank      # compare first-stage retrieval only
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from config.settings import settings
from evaluation.ragas_eval import DEFAULT_DATASET, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--k", type=int, default=settings.rag_top_k)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()
    if args.no_rerank:
        settings.rerank_enabled = False

    from vectorstore.hybrid_retriever import retrieve_with_papers

    rows = load_dataset(args.dataset)
    hits, rr_sum, ctx_hits = 0, 0.0, 0
    for row in rows:
        results, papers = retrieve_with_papers(row["question"], k=args.k)
        ranks = [i for i, p in enumerate(papers, start=1) if p.get("source") == row["source"]]
        rank = ranks[0] if ranks else None
        in_ctx = any(d.metadata.get("source") == row["source"] for d, _ in results)
        hits += rank is not None
        ctx_hits += in_ctx
        rr_sum += 1 / rank if rank else 0
        print(f"{'HIT ' if rank else 'MISS'} rank={rank or '-'} ctx={'y' if in_ctx else 'n'}  {row['question'][:80]}")
    n = len(rows)
    print(f"\npaper hit rate@{settings.max_papers}: {hits / n:.2f}   context hit rate@{args.k}: {ctx_hits / n:.2f}"
          f"   MRR: {rr_sum / n:.2f}   (n={n}, rerank={'on' if settings.rerank_enabled else 'off'})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
