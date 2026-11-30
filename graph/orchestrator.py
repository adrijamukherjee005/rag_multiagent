"""
LangGraph workflow (non-linear: guarded, cached, and fanned out to parallel agents):

    START
      -> input_guard ........ guardrail layer 1 (rules + safety/scope classifier)
           | blocked / greeting -> finalize
      -> contextualize ...... rewrite follow-ups into standalone questions (thread memory)
      -> check_cache ........ semantic cache, scoped to the current data version
           | hit -> finalize
      -> plan ............... planner picks 1-3 agents
      -> [rag | graph | sql | viz]   run in parallel (LangGraph Send fan-out)
      -> synthesize ......... fan-in: merge findings into one answer
      -> output_guard ....... guardrail layer 2 (citations, grounding, numbers, safety)
      -> save_cache ......... only answers that passed layer 2 are cached
      -> finalize ........... append the answer to the thread's message history
    END

The graph is compiled with a SqliteSaver checkpointer, so each thread's messages persist
and later turns can resolve references to earlier ones.
"""
from __future__ import annotations

import logging
import time
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send

from agents.graph_agent import run_graph_agent
from agents.planner_agent import plan_query
from agents.rag_agent import run_rag_agent
from agents.sql_agent import run_sql_agent
from agents.synthesizer import contextualize, merge_outputs, meta_answer
from agents.viz_agent import run_viz_agent
from config.settings import settings
from guardrails.input_guard import check_input, refusal_message
from guardrails.output_guard import check_output
from ingestion.versioning import current_data_version
from memory.chat_store import save_message
from memory.memory_manager import get_checkpointer, lookup_or_none, store_result

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

AGENT_FUNCS = {"rag": run_rag_agent, "graph": run_graph_agent, "sql": run_sql_agent, "viz": run_viz_agent}


def collect_outputs(old: list | None, new: list | None) -> list:
    """Reducer for parallel agent outputs; `None` resets it at the start of each turn."""
    if new is None:
        return []
    return (old or []) + new


class GraphState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    query: str
    standalone: str
    input_guard: dict
    route: str  # "blocked" | "meta" | "continue"
    from_cache: bool
    plan: dict
    agent_outputs: Annotated[list, collect_outputs]
    result: dict
    data_version: str


class AgentTask(TypedDict):
    agent: str
    question: str


# ----------------------------------------------------------------------------- nodes
def input_guard_node(state: GraphState) -> dict:
    if not settings.guardrails_enabled:
        return {"route": "continue", "input_guard": {"allowed": True, "category": "disabled", "checks": []},
                "standalone": state["query"]}
    decision = check_input(state["query"])
    update: dict[str, Any] = {"input_guard": decision.to_dict(), "standalone": decision.sanitized_query}
    if not decision.allowed:
        logger.info("Input blocked (%s): %s", decision.category, decision.reason)
        update.update(route="blocked", result={
            "answer": refusal_message(decision), "sector": "guardrail", "sectors": ["guardrail"], "blocked": True,
        })
    elif decision.is_meta:
        update.update(route="meta", result=meta_answer())
    else:
        update["route"] = "continue"
    return update


def contextualize_node(state: GraphState) -> dict:
    history = []
    for m in state.get("messages", [])[:-1]:  # last message is the current question
        role = "user" if isinstance(m, HumanMessage) else "assistant"
        history.append((role, str(m.content)))
    standalone = contextualize(state["standalone"], history)
    if standalone != state["standalone"]:
        logger.info("Follow-up rewritten: %r -> %r", state["standalone"], standalone)
    return {"standalone": standalone}


def check_cache_node(state: GraphState) -> dict:
    version = current_data_version()
    cached = lookup_or_none(state["standalone"], version)
    if cached is not None:
        logger.info("Cache hit (similarity=%s): %s", cached.get("_cache_similarity"), state["standalone"])
        return {"result": cached, "from_cache": True, "data_version": version}
    return {"from_cache": False, "data_version": version}


def plan_node(state: GraphState) -> dict:
    plan = plan_query(state["standalone"])
    logger.info("Plan: %s (%s, %s)", plan.agents, plan.source, plan.reasoning)
    return {"plan": plan.model_dump(), "agent_outputs": None}


def fan_out(state: GraphState) -> list[Send]:
    return [Send("run_agent", {"agent": a, "question": state["standalone"]}) for a in state["plan"]["agents"]]


def run_agent_node(task: AgentTask) -> dict:
    name = task["agent"]
    t0 = time.perf_counter()
    try:
        out = AGENT_FUNCS[name](task["question"])
    except Exception as e:  # noqa: BLE001
        logger.exception("Agent %s failed", name)
        out = {"answer": "", "sector": name, "error": True, "agent_error": f"{type(e).__name__}: {e}"}
    out.setdefault("sector", name)
    out["_agent_latency"] = round(time.perf_counter() - t0, 2)
    return {"agent_outputs": [out]}


def synthesize_node(state: GraphState) -> dict:
    order = {a: i for i, a in enumerate(state["plan"]["agents"])}
    outputs = sorted(state.get("agent_outputs") or [], key=lambda o: order.get(o.get("sector"), 99))
    result = merge_outputs(state["standalone"], outputs)
    result["plan"] = state["plan"]
    return {"result": result}


def output_guard_node(state: GraphState) -> dict:
    result = dict(state["result"])
    result["guardrails"] = {"input": state.get("input_guard"), "output": check_output(result)}
    return {"result": result}


def save_cache_node(state: GraphState) -> dict:
    result = state["result"]
    out_verdict = (result.get("guardrails") or {}).get("output", {}).get("verdict")
    if not result.get("error") and out_verdict == "pass":
        store_result(state["standalone"], result, state.get("data_version") or current_data_version())
    return {}


def finalize_node(state: GraphState) -> dict:
    result = state.get("result") or {"answer": "(no answer)", "sector": "error", "error": True}
    return {"messages": [AIMessage(content=str(result.get("answer", "")))]}


# ----------------------------------------------------------------------------- wiring
def build_graph():
    g = StateGraph(GraphState)
    g.add_node("input_guard", input_guard_node)
    g.add_node("contextualize", contextualize_node)
    g.add_node("check_cache", check_cache_node)
    g.add_node("plan", plan_node)
    g.add_node("run_agent", run_agent_node)
    g.add_node("synthesize", synthesize_node)
    g.add_node("output_guard", output_guard_node)
    g.add_node("save_cache", save_cache_node)
    g.add_node("finalize", finalize_node)

    g.add_edge(START, "input_guard")
    g.add_conditional_edges("input_guard", lambda s: "contextualize" if s["route"] == "continue" else "finalize",
                            ["contextualize", "finalize"])
    g.add_edge("contextualize", "check_cache")
    g.add_conditional_edges("check_cache", lambda s: "finalize" if s.get("from_cache") else "plan",
                            ["finalize", "plan"])
    g.add_conditional_edges("plan", fan_out, ["run_agent"])
    g.add_edge("run_agent", "synthesize")
    g.add_edge("synthesize", "output_guard")
    g.add_edge("output_guard", "save_cache")
    g.add_edge("save_cache", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=get_checkpointer())


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def ask(query: str, thread_id: str | None = None) -> dict[str, Any]:
    """
    Single entrypoint used by the CLI, Streamlit app, MCP server and A2A server.

    Persists the conversation (question + answer + result payload) to the chat store so
    full threads survive restarts and can be reopened in the UI.
    """
    tid = thread_id or settings.default_thread_id
    config = {"configurable": {"thread_id": tid}}
    save_message(tid, "user", query)
    t0 = time.perf_counter()
    final_state = get_graph().invoke(
        {"query": query, "messages": [HumanMessage(content=query)], "result": {}, "from_cache": False,
         "agent_outputs": None, "plan": {}, "route": ""},
        config=config,
    )
    result = dict(final_state["result"])
    result["_latency"] = round(time.perf_counter() - t0, 3)
    result["standalone_question"] = final_state.get("standalone")
    result["from_cache"] = bool(final_state.get("from_cache"))
    guards = dict(result.get("guardrails") or {})
    guards["input"] = final_state.get("input_guard")
    result["guardrails"] = guards

    from vectorstore.chroma_store import _strip_heavy

    save_message(tid, "assistant", result.get("answer", ""), meta=_strip_heavy(result))
    return result


def forget_thread(thread_id: str) -> None:
    """Delete a thread from both the chat store and the graph checkpointer."""
    from memory.chat_store import delete_thread

    delete_thread(thread_id)
    try:
        get_checkpointer().delete_thread(thread_id)
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not delete checkpoint thread %s: %s", thread_id, e)
