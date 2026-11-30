"""
Knowledge-graph agent: answers relationship and multi-hop questions by walking the
literature graph (entities, typed relations, supporting papers, evidence sentences)
instead of matching individual text chunks.
"""
from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import settings
from knowledge_graph.query import explore, load_graph, match_entities, to_dot
from llm.llm_factory import get_chat_llm

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

GRAPH_SYSTEM_PROMPT = """You are a research assistant explaining what a literature knowledge graph
shows about food proteins. The graph was built from sentences in research papers:
an edge means two concepts were discussed together in the same sentence; "(+)" means the
sentences mostly describe an increase or improvement, "(-)" a decrease or reduction.

Using ONLY the graph facts and evidence sentences provided:
- Answer from KEY FINDINGS first: name the concepts listed there, strongest (most papers) first.
- Do not name a method, protein or property that is not in the facts.
- Cite evidence sentences like [E1] when you use them.
- Co-occurrence is not proof of causation; say "papers report" or "is studied with".
- Be concise: a short paragraph or a few bullet points.
"""


def _format_facts(facts: dict) -> tuple[str, list[dict]]:
    lines: list[str] = []
    evidence: list[dict] = []

    def ev_ref(edge: dict) -> str:
        refs = []
        for ev in edge.get("evidence", [])[:2]:
            evidence.append(ev)
            refs.append(f"[E{len(evidence)}]")
        return " ".join(refs)

    def sign(e: dict) -> str:
        return " (+)" if e["positive"] > e["negative"] else " (-)" if e["negative"] > e["positive"] else ""

    if facts.get("findings"):
        lines.append("KEY FINDINGS (concepts linked to all of the question's entities, strongest first):")
        for f in facts["findings"][:8]:
            rels = "; ".join(f"{l['relation']} {l['with']}{sign(l)} in {l['papers']} papers" for l in f["links"])
            refs = []
            for ev in f.get("evidence", [])[:2]:
                evidence.append(ev)
                refs.append(f"[E{len(evidence)}]")
            lines.append(f"  - {f['entity']} ({f['type']}): {rels} {' '.join(refs)}")
    for ent in facts["entities"]:
        lines.append(f"ENTITY {ent['name']} ({ent['type']}), discussed in {ent['paper_count']} papers. Strongest links:")
        for e in ent["top_neighbors"][:6]:
            lines.append(f"  - {e['source']} --{e['relation']}{sign(e)}--> {e['target']} "
                         f"({e['target_type']}): {len(e['papers'])} papers {ev_ref(e)}")
    for e in facts["links"]:
        lines.append(f"DIRECT LINK {e['source']} --{e['relation']}{sign(e)}--> {e['target']}: "
                     f"{len(e['papers'])} papers, {e['weight']} sentences {ev_ref(e)}")
    for p in facts["paths"][:3]:
        hops = " ; ".join(f"{h['source']} -{h['relation']}- {h['target']} ({len(h['papers'])} papers)" for h in p["hops"])
        lines.append(f"PATH {' -> '.join(p['path'])}: {hops}")
    if facts["papers"]:
        lines.append("PAPERS discussing these entities:")
        for p in facts["papers"][:5]:
            lines.append(f"  - {p.get('title')} ({p.get('year') or 'n.d.'})")
    lines.append("\nEVIDENCE SENTENCES:")
    titles = {p["paper_id"]: p.get("title") for p in facts["papers"]}
    g = load_graph()
    for i, ev in enumerate(evidence, start=1):
        title = titles.get(ev["paper_id"]) or g.nodes.get(f"paper:{ev['paper_id']}", {}).get("title", ev["paper_id"])
        ev["n"] = i
        ev["title"] = title
        lines.append(f"[E{i}] ({title}) {ev['sentence']}")
    return "\n".join(lines), evidence


def run_graph_agent(query: str) -> dict:
    g = load_graph()
    entities = match_entities(query, g)
    if not entities:
        return {"answer": "", "sector": "graph", "entities": [], "papers": [], "evidence": [],
                "note": "No knowledge-graph entities recognised in the question."}

    facts = explore(entities, g, question=query)
    fact_text, evidence = _format_facts(facts)
    llm = get_chat_llm()
    response = llm.invoke([
        SystemMessage(content=GRAPH_SYSTEM_PROMPT),
        HumanMessage(content=f"GRAPH FACTS:\n{fact_text}\n\nQUESTION: {query}"),
    ])
    papers = [{
        "paper_id": p["paper_id"], "title": p.get("title"), "authors": p.get("authors"),
        "year": p.get("year"), "journal": p.get("journal"), "doi": p.get("doi"), "url": p.get("url"),
        "source": p.get("source"), "matched_entities": list(p.get("mentions", {}).keys()),
    } for p in facts["papers"]]
    return {
        "answer": str(response.content).strip(),
        "sector": "graph",
        "entities": [e["name"] for e in facts["entities"]],
        "graph_dot": to_dot(facts),
        "findings": [
            {"entity": f["entity"], "type": f["type"], "support_papers": f["support_papers"],
             "links": f["links"]} for f in facts["findings"][:8]
        ],
        "relations": [
            {k: e[k] for k in ("source", "relation", "target", "positive", "negative")} | {"papers": len(e["papers"])}
            for ent in facts["entities"] for e in ent["top_neighbors"][:6]
        ],
        "evidence": evidence,
        "contexts": [ev["sentence"] for ev in evidence],
        "papers": papers,
    }
