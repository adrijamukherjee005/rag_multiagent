"""
Read-side of the knowledge graph: entity matching, neighbourhoods, multi-hop paths,
supporting papers and a Graphviz DOT rendering for the UI.
"""
from __future__ import annotations

import json
import threading
from itertools import combinations
from pathlib import Path

import networkx as nx

from config.settings import settings
from knowledge_graph import ontology as onto

_lock = threading.Lock()
_cache: tuple[float, nx.Graph] | None = None


def load_graph() -> nx.Graph:
    """Load the persisted graph, reloading automatically when the file changes."""
    global _cache
    path = Path(settings.kg_path)
    if not path.exists():
        return nx.Graph()
    mtime = path.stat().st_mtime
    with _lock:
        if _cache is None or _cache[0] != mtime:
            data = json.loads(path.read_text(encoding="utf-8"))
            _cache = (mtime, nx.node_link_graph(data, edges="links"))
        return _cache[1]


def entity_nodes(g: nx.Graph) -> list[str]:
    return [n for n, d in g.nodes(data=True) if d.get("kind") == "entity"]


def match_entities(text: str, g: nx.Graph | None = None) -> list[str]:
    """Ontology entities mentioned in `text` that exist in the graph, most specific first."""
    g = g if g is not None else load_graph()
    found = onto.find_entities(text)
    present = [n for n in found if n in g]
    # Rarer entities are more informative ("glycinin" over "protein source: soy").
    return sorted(present, key=lambda n: g.nodes[n].get("paper_count", 0))


def _paper_info(g: nx.Graph, pid: str) -> dict:
    d = g.nodes.get(f"paper:{pid}", {})
    return {k: d.get(k) for k in ("title", "authors", "year", "journal", "doi", "url", "source")} | {"paper_id": pid}


# Reading order for relation phrases: "ultrasound modifies solubility", "pea used in meat analogue".
_TYPE_ORDER = {onto.PROCESS: 0, onto.SOURCE: 1, onto.PROTEIN: 2, onto.PROPERTY: 3, onto.APPLICATION: 4,
               onto.METHOD: 5, onto.THEME: 6}


def _edge_view(g: nx.Graph, a: str, b: str) -> dict:
    d = g.edges[a, b]
    if _TYPE_ORDER.get(g.nodes[a].get("type"), 9) > _TYPE_ORDER.get(g.nodes[b].get("type"), 9):
        a, b = b, a
    return {
        "source": a, "target": b,
        "source_type": g.nodes[a].get("type"), "target_type": g.nodes[b].get("type"),
        "relation": d.get("relation"), "weight": d.get("weight", 0),
        "papers": d.get("papers", []), "positive": d.get("positive", 0),
        "negative": d.get("negative", 0), "evidence": d.get("evidence", []),
    }


def neighbors(entity: str, types: list[str] | None = None, top: int = 10, g: nx.Graph | None = None) -> list[dict]:
    g = g if g is not None else load_graph()
    if entity not in g:
        return []
    out = []
    for nb in g.neighbors(entity):
        nd = g.nodes[nb]
        if nd.get("kind") != "entity" or (types and nd.get("type") not in types):
            continue
        out.append(_edge_view(g, entity, nb))
    return sorted(out, key=lambda e: (len(e["papers"]), e["weight"]), reverse=True)[:top]


def entity_paths(a: str, b: str, max_hops: int = 3, limit: int = 3, g: nx.Graph | None = None) -> list[list[str]]:
    """Strongest short paths between two entities through other entities only."""
    g = g if g is not None else load_graph()
    if a not in g or b not in g:
        return []
    ents = g.subgraph(entity_nodes(g))
    if a not in ents or b not in ents:
        return []
    # Edge cost falls as evidence grows, so well-supported links are preferred.
    cost = lambda u, v, d: 1.0 / (1 + len(d.get("papers", [])))  # noqa: E731
    try:
        paths = nx.shortest_simple_paths(ents, a, b, weight=cost)
        out = []
        for p in paths:
            if len(p) - 1 > max_hops:
                break
            out.append(p)
            if len(out) >= limit:
                break
        return out
    except nx.NetworkXNoPath:
        return []


def papers_for(entities: list[str], limit: int = 8, g: nx.Graph | None = None) -> list[dict]:
    """Papers mentioning all of `entities` (falls back to any), ranked by mention strength."""
    g = g if g is not None else load_graph()
    ents = [e for e in entities if e in g]
    if not ents:
        return []
    per_entity = []
    for e in ents:
        per_entity.append({
            nb.split("paper:", 1)[1]: g.edges[e, nb].get("weight", 0)
            for nb in g.neighbors(e) if nb.startswith("paper:")
        })
    common = set(per_entity[0])
    for m in per_entity[1:]:
        common &= set(m)
    pool = common or set().union(*per_entity)
    scored = sorted(pool, key=lambda pid: sum(m.get(pid, 0) for m in per_entity), reverse=True)
    out = []
    for pid in scored[:limit]:
        info = _paper_info(g, pid)
        info["mentions"] = {e: m.get(pid, 0) for e, m in zip(ents, per_entity) if m.get(pid)}
        info["mentions_all"] = pid in common
        out.append(info)
    return out


_FOCUS_WORDS = [
    (onto.PROCESS, r"process\w*|method\w*|treat\w*|techni\w*|technolog\w*|modif\w*|pre-?treat\w*"),
    (onto.PROPERTY, r"propert\w*|functional\w*|function"),
    (onto.APPLICATION, r"applicat\w*|products?|used (in|for)|uses"),
    (onto.SOURCE, r"sources?|crops?|which (plants?|legumes?|pulses?|foods?)"),
    (onto.PROTEIN, r"which proteins?|protein fractions?|globulins?"),
    (onto.METHOD, r"analy\w*|tools?|computational|model(l)?ing|simulat\w*"),
]


def focus_types(question: str) -> list[str]:
    """Entity types the question asks *for* ("which processing methods ..." -> processing_method)."""
    import re

    return [t for t, pat in _FOCUS_WORDS if re.search(rf"\b({pat})\b", question, re.I)]


def shared_neighbors(entities: list[str], types: list[str] | None = None, top: int = 8,
                     g: nx.Graph | None = None) -> list[dict]:
    """Entities linked to *every* query entity (the multi-hop answer), strongest first.

    E.g. for [soy, solubility] restricted to processing_method: the processes that papers
    discuss both with soy and with solubility, with the polarity of the property link.
    """
    g = g if g is not None else load_graph()
    ents = [e for e in entities if e in g]
    if not ents:
        return []
    candidates = None
    for e in ents:
        nbs = {n for n in g.neighbors(e) if g.nodes[n].get("kind") == "entity" and n not in ents}
        candidates = nbs if candidates is None else candidates & nbs
    out = []
    for c in candidates or ():
        if types and g.nodes[c].get("type") not in types:
            continue
        links = [_edge_view(g, e, c) for e in ents]
        support = min(len(link["papers"]) for link in links)
        out.append({
            "entity": c, "type": g.nodes[c].get("type"), "support_papers": support,
            "links": [{"with": e, "relation": link["relation"], "papers": len(link["papers"]),
                       "positive": link["positive"], "negative": link["negative"]} for e, link in zip(ents, links)],
            "evidence": [ev for link in links for ev in link["evidence"][:1]],
        })
    return sorted(out, key=lambda r: (r["support_papers"], sum(l["papers"] for l in r["links"])), reverse=True)[:top]


def explore(entities: list[str], g: nx.Graph | None = None, question: str = "") -> dict:
    """Structured graph facts for a set of query entities (what the graph agent reasons over)."""
    g = g if g is not None else load_graph()
    ents = [e for e in entities if e in g][:4]
    types = focus_types(question) if question else []
    facts: dict = {"entities": [], "links": [], "paths": [], "papers": [], "findings": [], "focus_types": types}
    for e in ents:
        nd = g.nodes[e]
        facts["entities"].append({
            "name": e, "type": nd.get("type"), "origin": nd.get("origin"),
            "paper_count": nd.get("paper_count", 0),
            "top_neighbors": neighbors(e, types=types or None, top=8, g=g) or neighbors(e, top=8, g=g),
        })
    # The multi-hop answer: what connects to all query entities (of the requested type).
    facts["findings"] = shared_neighbors(ents, types=types or None, g=g) if len(ents) >= 2 else [
        {"entity": n["target"], "type": n["target_type"], "support_papers": len(n["papers"]),
         "links": [{"with": n["source"], "relation": n["relation"], "papers": len(n["papers"]),
                    "positive": n["positive"], "negative": n["negative"]}],
         "evidence": n["evidence"][:1]}
        for n in (facts["entities"][0]["top_neighbors"] if facts["entities"] else [])
    ]
    for a, b in combinations(ents, 2):
        if g.has_edge(a, b):
            facts["links"].append(_edge_view(g, a, b))
        for p in entity_paths(a, b, g=g):
            if len(p) > 2:
                facts["paths"].append({
                    "path": p,
                    "hops": [_edge_view(g, u, v) for u, v in zip(p, p[1:])],
                })
    facts["papers"] = papers_for(ents + [f["entity"] for f in facts["findings"][:2]], g=g) or papers_for(ents, g=g)
    return facts


def to_dot(facts: dict, max_nodes: int = 8) -> str:
    """Graphviz DOT: the question's entities (outlined) and the strongest concepts linked to
    them. Line width = number of supporting papers; colour = polarity (green: papers mostly
    report an increase/improvement, red: a decrease, grey: neutral). Details are in hover
    tooltips so the drawing stays legible."""
    colors = {
        onto.SOURCE: "#12988a", onto.PROTEIN: "#5b6cdd", onto.PROPERTY: "#c8891b",
        onto.PROCESS: "#d6456b", onto.APPLICATION: "#7c4dbd", onto.METHOD: "#64748b",
        onto.THEME: "#2f855a",
    }
    g = load_graph()
    focus = [e["name"] for e in facts.get("entities", [])]
    # Prefer multi-hop findings; otherwise the strongest neighbours of the focus entities.
    others = [f["entity"] for f in facts.get("findings", [])]
    if not others:
        for ent in facts.get("entities", []):
            others += [n["target"] for n in ent.get("top_neighbors", [])]
    others = [o for o in dict.fromkeys(others) if o not in focus][: max(max_nodes - len(focus), 3)]
    nodes = focus + others

    def q(text: str) -> str:
        return '"' + str(text).replace('"', "'") + '"'

    lines = [
        "graph KG {",
        '  graph [layout=neato, overlap=false, sep="+18", splines=curved, bgcolor="transparent", pad=0.3];',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, fontcolor="white", '
        'penwidth=0, margin="0.18,0.08"];',
        '  edge [fontname="Helvetica", fontsize=9, fontcolor="#55627a"];',
    ]
    for n in nodes:
        t = g.nodes[n].get("type", "") if n in g else ""
        outline = ', penwidth=3, color="#1c2333"' if n in focus else ""
        tip = f"{n} ({t.replace('_', ' ')}), {g.nodes[n].get('paper_count', 0) if n in g else 0} papers"
        lines.append(f'  {q(n)} [fillcolor="{colors.get(t, "#64748b")}", tooltip={q(tip)}{outline}];')
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            if not g.has_edge(a, b) or (a not in focus and b not in focus):
                continue
            e = _edge_view(g, a, b)
            n_papers = len(e["papers"])
            color = "#2f855a" if e["positive"] > e["negative"] else "#d6456b" if e["negative"] > e["positive"] else "#9aa5b8"
            tip = f'{a} {e["relation"]} {b}: {n_papers} papers, +{e["positive"]}/-{e["negative"]} sentences'
            label = f', label={q(e["relation"].replace("_", " "))}' if a in focus and b in focus else ""
            lines.append(f'  {q(a)} -- {q(b)} [penwidth={min(1 + n_papers / 2, 6):.1f}, color="{color}", '
                         f'tooltip={q(tip)}{label}];')
    lines.append("}")
    return "\n".join(lines)


def stats(g: nx.Graph | None = None) -> dict:
    g = g if g is not None else load_graph()
    papers = sum(1 for _, d in g.nodes(data=True) if d.get("kind") == "paper")
    by_type: dict[str, int] = {}
    for _, d in g.nodes(data=True):
        if d.get("kind") == "entity":
            by_type[d.get("type")] = by_type.get(d.get("type"), 0) + 1
    links = sum(1 for _, _, d in g.edges(data=True) if d.get("relation") != "mentioned_in")
    return {"papers": papers, "entities": sum(by_type.values()), "entity_types": by_type, "relations": links}
