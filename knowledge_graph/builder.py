"""
Builds the research knowledge graph from the ingested paper chunks.

Nodes
  paper:<paper_id>   one per paper (title, authors, year, journal, doi, url)
  <entity name>      one per ontology entity found in the corpus (type, origin, counts)

Edges
  entity -- paper    "mentioned_in", weight = number of mentions in that paper
  entity -- entity   co-occurrence in the same sentence, with:
                       relation  typed label inferred from the two entity types
                                 (e.g. processing_method -> functional_property = "modifies")
                       weight    number of distinct sentences
                       papers    supporting paper ids
                       polarity  counts of "increase/improve" vs "decrease/reduce" wording
                       evidence  up to 3 example sentences with their paper id

The graph is what makes retrieval non-linear: the graph agent can answer relational
and multi-hop questions ("which treatments improve pea protein solubility, and which
papers say so?") by walking edges instead of matching one chunk at a time.
"""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path

import networkx as nx

from config.settings import settings
from knowledge_graph import ontology as onto
from utils.text import strip_reference_markers

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_POSITIVE = re.compile(r"\b(increas|improv|enhanc|higher|promot|strengthen|boost)\w*", re.I)
_NEGATIVE = re.compile(r"\b(decreas|reduc|lower|impair|inhibit|weaken|diminish)\w*", re.I)

_RELATIONS: dict[frozenset, str] = {
    frozenset({onto.PROCESS, onto.PROPERTY}): "modifies",
    frozenset({onto.PROCESS, onto.SOURCE}): "applied_to",
    frozenset({onto.PROCESS, onto.PROTEIN}): "applied_to",
    frozenset({onto.SOURCE, onto.PROTEIN}): "contains",
    frozenset({onto.SOURCE, onto.PROPERTY}): "has_property",
    frozenset({onto.PROTEIN, onto.PROPERTY}): "has_property",
    frozenset({onto.SOURCE, onto.APPLICATION}): "used_in",
    frozenset({onto.PROTEIN, onto.APPLICATION}): "used_in",
    frozenset({onto.PROPERTY, onto.APPLICATION}): "important_for",
    frozenset({onto.PROCESS, onto.APPLICATION}): "used_to_make",
}


def relation_for(type_a: str, type_b: str, origins: tuple[str, str] = ("", "")) -> str:
    # Animal foods discussed alongside plant-based products are being compared, not used in them.
    if {type_a, type_b} == {onto.SOURCE, onto.APPLICATION} and "animal" in origins:
        return "compared_with"
    if onto.METHOD in (type_a, type_b):
        return "studied_with"
    if onto.THEME in (type_a, type_b):
        return "related_to"
    return _RELATIONS.get(frozenset({type_a, type_b}), "co_occurs_with")


def _body_text(doc_text: str, meta: dict) -> str:
    """Chunks are stored as 'title\\n[section]\\ntext'; strip the header for extraction."""
    title = meta.get("title") or ""
    if title and doc_text.startswith(title):
        parts = doc_text.split("\n", 2)
        return parts[2] if len(parts) == 3 else ""
    return doc_text


def build_graph(chunks: list[tuple[str, dict]]) -> nx.Graph:
    """Build the graph from (chunk text, chunk metadata) pairs."""
    entities = onto.by_name()
    g = nx.Graph()
    paper_mentions: dict[tuple[str, str], int] = defaultdict(int)
    pair_sentences: dict[tuple[str, str], set] = defaultdict(set)
    pair_papers: dict[tuple[str, str], set] = defaultdict(set)
    pair_polarity: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    pair_evidence: dict[tuple[str, str], list[dict]] = defaultdict(list)
    seen_titles: set[str] = set()

    for text, meta in chunks:
        pid = meta.get("paper_id") or meta.get("source", "unknown")
        paper_node = f"paper:{pid}"
        if paper_node not in g:
            g.add_node(
                paper_node, kind="paper", title=meta.get("title", pid), authors=meta.get("authors", ""),
                year=meta.get("year"), journal=meta.get("journal", ""), doi=meta.get("doi", ""),
                url=meta.get("url", ""), source=meta.get("source", ""),
            )
        if pid not in seen_titles:
            seen_titles.add(pid)
            for name, n in onto.find_entities(meta.get("title", "")).items():
                paper_mentions[(name, pid)] += n * 3  # title mentions signal the paper's focus

        body = _body_text(text, meta)
        for sentence in _SENT_SPLIT.split(body):
            if len(sentence) < 25:
                continue
            found = onto.find_entities(sentence)
            for name, n in found.items():
                paper_mentions[(name, pid)] += n
            names = sorted(found)
            if len(names) < 2:
                continue
            sent_key = (pid, sentence.strip().lower()[:200])
            pos = bool(_POSITIVE.search(sentence))
            neg = bool(_NEGATIVE.search(sentence))
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    key = (a, b)
                    if sent_key in pair_sentences[key]:
                        continue  # same sentence seen again through chunk overlap
                    pair_sentences[key].add(sent_key)
                    pair_papers[key].add(pid)
                    pair_polarity[key][0] += int(pos and not neg)
                    pair_polarity[key][1] += int(neg and not pos)
                    if len(pair_evidence[key]) < 3 and len(sentence) <= 600:
                        pair_evidence[key].append({"paper_id": pid, "sentence": strip_reference_markers(sentence).strip(),
                                                   "chunk_id": meta.get("chunk_id", "")})

    # entity nodes + mention edges
    entity_papers: dict[str, set] = defaultdict(set)
    entity_mentions: dict[str, int] = defaultdict(int)
    for (name, pid), n in paper_mentions.items():
        entity_papers[name].add(pid)
        entity_mentions[name] += n
    for name, papers in entity_papers.items():
        ent = entities[name]
        g.add_node(name, kind="entity", type=ent.type, origin=ent.attrs.get("origin", ""),
                   mentions=entity_mentions[name], paper_count=len(papers))
    for (name, pid), n in paper_mentions.items():
        g.add_edge(name, f"paper:{pid}", relation="mentioned_in", weight=n)

    for (a, b), sentences in pair_sentences.items():
        g.add_edge(
            a, b,
            relation=relation_for(entities[a].type, entities[b].type,
                                  (entities[a].attrs.get("origin", ""), entities[b].attrs.get("origin", ""))),
            weight=len(sentences),
            papers=sorted(pair_papers[(a, b)]),
            positive=pair_polarity[(a, b)][0],
            negative=pair_polarity[(a, b)][1],
            evidence=pair_evidence[(a, b)],
        )
    return g


def save_graph(g: nx.Graph, path: str | None = None) -> Path:
    out = Path(path or settings.kg_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = nx.node_link_data(g, edges="links")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=str), encoding="utf-8")
    tmp.replace(out)  # atomic swap so readers never see a half-written graph
    return out


def build_graph_from_collection() -> nx.Graph:
    from vectorstore.chroma_store import get_document_collection

    data = get_document_collection().get(include=["documents", "metadatas"])
    chunks = list(zip(data["documents"], data["metadatas"]))
    g = build_graph(chunks)
    path = save_graph(g)
    papers = sum(1 for _, d in g.nodes(data=True) if d.get("kind") == "paper")
    logger.info(
        "Knowledge graph: %d papers, %d entities, %d edges -> %s",
        papers, g.number_of_nodes() - papers, g.number_of_edges(), path,
    )
    return g


if __name__ == "__main__":
    build_graph_from_collection()
