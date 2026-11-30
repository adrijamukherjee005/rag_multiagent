"""
Planner agent: decides which specialist agents should work on a question.

Unlike a single-choice router, the planner may select several agents; the
orchestrator runs them in parallel and a synthesizer merges their findings
(a non-linear, fan-out / fan-in workflow).

Agents:
  rag    research papers: findings, mechanisms, methods, summaries + matching papers
  graph  knowledge graph: relationships between proteins, processes, properties and
         applications across the literature, multi-hop links, which papers connect them
  sql    numeric analysis over the loaded spreadsheets (and charts of that data)
  viz    the user typed or pasted numbers in the message and wants them plotted

Deterministic rules run before and after the LLM so planning stays correct even
with a small local model.
"""
from __future__ import annotations

import logging
import re

from pydantic import BaseModel, Field

from config.settings import settings
from llm.structured import invoke_json

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

AGENTS = ("rag", "graph", "sql", "viz")


class Plan(BaseModel):
    agents: list[str] = Field(default_factory=list)
    reasoning: str = ""
    source: str = "llm"  # llm | rules | fallback


PLANNER_PROMPT = """You plan which specialist agents answer a food-science researcher's question.

Agents:
- "rag": searches the research-paper library. Use for questions about findings, mechanisms,
  methods, definitions, comparisons or summaries described in papers.
- "graph": the literature knowledge graph. Use for RELATIONSHIP questions: which processes
  affect which properties, how two entities are connected, which proteins are used in which
  applications, which papers study X together with Y.
- "sql": runs SQL over these loaded tables. Use for numbers, rankings, averages, counts,
  comparisons or charts of the table data:
{schema}
- "viz": ONLY when the user's message itself contains the numbers to plot.

Choose one agent, or two when the question clearly needs both (for example a numeric
comparison from the tables plus what the papers say about it).

Reply with JSON only: {{"agents": ["rag"], "reasoning": "<one short sentence>"}}
"""

_RELATIONAL = re.compile(
    r"\b(relationship|related|relate|connect(ed|ion)?|link(ed|s)?|associat\w*|affect\w*|influenc\w*|"
    r"impact\w*|improv\w*|enhanc\w*|which (methods|processes|treatments|proteins|applications)|"
    r"knowledge graph|network|co-?occur\w*|between .+ and )\b",
    re.I,
)
_DATA_WORDS = re.compile(
    r"\b(average|mean|median|sum|total|count|how many|highest|lowest|top \d+|rank\w*|max\w*|min\w*|"
    r"per 100 ?g|mg/g|amino acid score|table|dataset|spreadsheet|chart|plot|graph of|bar|histogram)\b",
    re.I,
)


_GENERIC = {"table", "rows", "text", "float", "bigint", "integer", "values", "real", "varchar",
            # generic domain words appear in paper questions too; they are not a table signal
            "plant", "animal", "protein", "food", "foods", "category", "source", "legume",
            "cereal", "dairy", "meat", "seed", "group", "data"}


def _table_signal(question: str, schema: str) -> tuple[bool, bool]:
    """(strong, weak): strong = a multi-word column name is mentioned ("limiting amino acid"),
    weak = a single column name or a categorical value from the tables is mentioned."""
    q = question.lower()
    tokens = set(re.findall(r"[a-z][a-z0-9_]{3,}", schema.lower())) - _GENERIC
    strong = any("_" in t and t.count("_") <= 4 and (t in q or t.replace("_", " ") in q) for t in tokens
                 if not t.startswith(("protein_sources",)))
    weak = any(re.search(rf"\b{re.escape(t.replace('_', ' '))}\b", q) for t in tokens)
    return strong, weak


def plan_query(question: str) -> Plan:
    from agents.viz_agent import looks_like_inline_data
    from database.db_manager import get_schema_description, list_tables
    from knowledge_graph.query import load_graph, match_entities

    has_tables = bool(list_tables())
    graph = load_graph() if settings.kg_enabled else None
    has_graph = graph is not None and graph.number_of_nodes() > 0
    entities = match_entities(question, graph) if has_graph else []

    # Rule: numbers typed into the message + a plotting verb -> viz only.
    if looks_like_inline_data(question):
        return Plan(agents=["viz"], reasoning="The message contains data to plot.", source="rules")

    schema = get_schema_description() if has_tables else "(no tables loaded)"
    try:
        data = invoke_json(PLANNER_PROMPT.format(schema=schema), question)
        raw = data.get("agents") or data.get("agent") or []
        agents = [raw] if isinstance(raw, str) else list(raw)
        plan = Plan(agents=[a for a in (str(x).lower().strip() for x in agents) if a in AGENTS],
                    reasoning=str(data.get("reasoning", ""))[:300])
    except Exception as e:  # noqa: BLE001
        logger.warning("Planner LLM failed (%s); using keyword rules.", e)
        plan = Plan(agents=[], reasoning="Keyword rules (planner unavailable).", source="fallback")

    # --- deterministic corrections ---------------------------------------------------
    agents = list(dict.fromkeys(plan.agents))
    if "viz" in agents:
        agents.remove("viz")  # inline data was not detected; viz has nothing to plot
    if "sql" in agents and not has_tables:
        agents.remove("sql")
    if "graph" in agents and (not has_graph or not entities):
        agents.remove("graph")
    if has_tables and "sql" not in agents:
        strong, weak = _table_signal(question, schema)
        if strong or (weak and _DATA_WORDS.search(question)):
            agents.insert(0, "sql")
    if has_graph and len(entities) >= 1 and _RELATIONAL.search(question) and "graph" not in agents:
        agents.append("graph")
    if not agents:
        agents = ["rag"]
    # Relationship questions are answered best with evidence text alongside the graph.
    if agents == ["graph"]:
        agents.append("rag")
    plan.agents = agents[:3]
    return plan
