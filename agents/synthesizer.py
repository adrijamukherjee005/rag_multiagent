"""
Fan-in and conversation helpers:
  - `merge_outputs()`  combines the outputs of the agents that ran in parallel into a
                       single result (one LLM call to write a unified answer when more
                       than one agent produced an answer; pass-through otherwise).
  - `contextualize()`  rewrites a follow-up ("what about pea?") into a standalone
                       question using recent conversation turns, so retrieval, SQL and
                       the semantic cache all see the full intent.
  - `meta_answer()`    answers greetings / "what can you do" with live library stats.
"""
from __future__ import annotations

import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import settings
from llm.llm_factory import get_chat_llm
from llm.structured import invoke_json

logger = logging.getLogger(__name__)

SYNTH_PROMPT = """You combine findings from specialist agents into one answer for a food scientist.
- Use ONLY the agent findings below; do not add facts.
- Keep every citation marker exactly as written ([1], [E2], ...).
- Lead with the direct answer, then supporting detail. Be concise.
- If findings disagree or one agent found nothing, say so briefly."""

CONTEXT_PROMPT = """Rewrite the user's latest message as a standalone question, resolving pronouns
and references ("it", "they", "that protein", "what about ...") using the conversation.
If it is already standalone, return it unchanged. Do not answer it, and do not add any
topic, comparison or detail the user did not ask about.
Reply with JSON only: {"standalone": "<question>"}"""

# Phrases that only make sense as a continuation of the conversation.
_FOLLOWUP_PHRASE = re.compile(
    r"^(and|also|what about|how about|and what|then|same for|now)\b|\b(instead|as well|the same|the former|"
    r"the latter|mentioned (above|earlier|before)|you (said|mentioned))\b",
    re.I,
)
# Pronouns that need a referent; only treated as follow-ups in short questions.
_PRONOUN = re.compile(r"\b(it|its|they|them|their|these|those|this one|that one|he|she)\b", re.I)


def _is_followup(question: str) -> bool:
    if _FOLLOWUP_PHRASE.search(question.strip()):
        return True
    return len(question.split()) <= 12 and bool(_PRONOUN.search(question))


_LABELS = {"rag": "Research papers", "graph": "Knowledge graph", "sql": "Data tables", "viz": "Your data"}


def merge_outputs(question: str, outputs: list[dict]) -> dict:
    useful = [o for o in outputs if str(o.get("answer", "")).strip()]
    if not useful:
        useful = outputs[:1] or [{"answer": "No agent produced an answer.", "sector": "error", "error": True}]

    merged: dict = {
        "sectors": [o.get("sector") for o in outputs],
        "sector": useful[0].get("sector") if len(useful) == 1 else "multi",
        "agent_outputs": outputs,
    }
    # Carry over structured artefacts (one of each kind is produced per run).
    for o in outputs:
        for key in ("sources", "papers", "sql", "plot", "plot_error", "table_preview", "columns", "row_count",
                    "graph_dot", "relations", "evidence", "entities", "findings", "attempts"):
            if o.get(key) and key not in merged:
                merged[key] = o[key]
    merged["contexts"] = [c for o in outputs for c in (o.get("contexts") or [])]
    if any(o.get("papers") for o in outputs):  # union of papers, rag order first
        seen, papers = set(), []
        for o in outputs:
            for p in o.get("papers") or []:
                if p["paper_id"] not in seen:
                    seen.add(p["paper_id"])
                    papers.append(p)
        merged["papers"] = papers[: settings.max_papers + 3]

    if len(useful) == 1:
        merged["answer"] = useful[0]["answer"]
        merged["error"] = useful[0].get("error", False)
        return merged

    findings = "\n\n".join(f"## {_LABELS.get(o.get('sector'), o.get('sector'))}\n{o['answer']}" for o in useful)
    sections = "\n\n".join(f"**{_LABELS.get(o.get('sector'), o.get('sector'))}**\n\n{o['answer']}" for o in useful)
    try:
        llm = get_chat_llm()
        synthesized = str(llm.invoke([
            SystemMessage(content=SYNTH_PROMPT),
            HumanMessage(content=f"QUESTION: {question}\n\nAGENT FINDINGS:\n{findings}"),
        ]).content).strip()
        merged["answer"] = synthesized if _keeps_citations(findings, synthesized) else sections
        merged["synthesis"] = "llm" if merged["answer"] is synthesized else "sections"
    except Exception as e:  # noqa: BLE001
        logger.warning("Synthesis failed (%s); returning sectioned answers.", e)
        merged["answer"], merged["synthesis"] = sections, "sections"
    return merged


_CITE = re.compile(r"\[E?\d+\]")


def _keeps_citations(source_text: str, merged_text: str) -> bool:
    """The merged answer must keep most citations and must not invent new ones."""
    before, after = set(_CITE.findall(source_text)), set(_CITE.findall(merged_text))
    if not before:
        return True
    return not (after - before) and len(after) >= 0.6 * len(before)


def contextualize(question: str, history: list[tuple[str, str]]) -> str:
    """history: [(role, content), ...] oldest first, excluding the current question."""
    if not history or not _is_followup(question):
        return question
    turns = history[-2 * settings.history_turns:]
    convo = "\n".join(f"{role.upper()}: {content[:600]}" for role, content in turns)
    try:
        data = invoke_json(CONTEXT_PROMPT, f"CONVERSATION:\n{convo}\n\nLATEST MESSAGE: {question}")
        standalone = str(data.get("standalone", "")).strip()
        return standalone if 5 <= len(standalone) <= 1000 else question
    except Exception as e:  # noqa: BLE001
        logger.warning("Contextualize failed (%s); using the raw question.", e)
        return question


def meta_answer() -> dict:
    from database.db_manager import list_tables
    from knowledge_graph.query import stats

    try:
        kg = stats()
    except Exception:  # noqa: BLE001
        kg = {"papers": 0, "entities": 0, "relations": 0}
    tables = list_tables()
    answer = (
        "I'm a research assistant for plant and animal protein and food-functionality research. I can:\n\n"
        f"- **Answer questions from the paper library** ({kg['papers']} papers) with numbered citations and a "
        "list of the matching papers.\n"
        f"- **Explore the knowledge graph** ({kg['entities']} concepts, {kg['relations']} relations), e.g. "
        "*Which processing methods improve the solubility of pea protein?*\n"
        f"- **Analyse the data tables** ({', '.join(tables) or 'none loaded yet'}) with SQL and charts, e.g. "
        "*Compare the average amino acid score of plant and animal foods as a bar chart.*\n"
        "- **Plot numbers you type in**, e.g. *Plot protein content: soy 36, pea 23, lentil 25, rice 7.5*.\n\n"
        "Every question passes an input safety check, and every answer is checked for grounding and citations."
    )
    return {"answer": answer, "sector": "meta", "sectors": ["meta"]}
