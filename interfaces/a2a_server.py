"""
A2A (Agent2Agent protocol) server: publishes the research assistant as an agent that
other agents (any framework that speaks A2A) can discover and delegate tasks to.

  Agent card : http://A2A_HOST:A2A_PORT/.well-known/agent-card.json
  JSON-RPC   : http://A2A_HOST:A2A_PORT/a2a/jsonrpc   (A2A v1.0, v0.3 compatible)
  REST       : http://A2A_HOST:A2A_PORT/a2a/rest

Each task runs the full guarded pipeline. The A2A context_id maps to the conversation
thread, so a client agent can ask follow-up questions in the same context. Results are
returned as artifacts: the answer text, a structured JSON part (sources, papers, SQL,
graph findings, guardrail verdict) and the chart PNG when one was produced.

Run:
    python -m interfaces.a2a_server
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import uvicorn
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes, create_rest_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentProvider,
    AgentSkill,
    Part,
    Task,
    TaskState,
    TaskStatus,
)
from google.protobuf import json_format, struct_pb2
from starlette.applications import Starlette

from config.settings import settings

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)


def build_agent_card(base_url: str) -> AgentCard:
    return AgentCard(
        name="Food Protein Research Assistant",
        description=(
            "Multi-agent RAG assistant for plant and animal protein and food-functionality research: "
            "answers from a research-paper library with citations, explores a literature knowledge graph, "
            "runs SQL over protein composition data and returns charts. Guarded by input and output guardrails."
        ),
        provider=AgentProvider(organization="Food protein research project", url=base_url),
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=True, push_notifications=False),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain", "application/json", "image/png"],
        skills=[
            AgentSkill(
                id="literature_qa", name="Literature Q&A",
                description="Answer research questions from the paper library with numbered citations "
                            "and the list of matching papers.",
                tags=["rag", "papers", "plant protein", "food functionality"],
                examples=["How does ultrasound treatment change the emulsifying properties of pea protein?"],
            ),
            AgentSkill(
                id="knowledge_graph", name="Knowledge graph exploration",
                description="Relationships between protein sources, proteins, functional properties, processing "
                            "methods and applications across the literature, with supporting papers.",
                tags=["knowledge graph", "relationships", "multi-hop"],
                examples=["Which processing methods improve the solubility of soy protein?"],
            ),
            AgentSkill(
                id="data_analysis", name="Protein data analysis and charts",
                description="SQL over the loaded protein composition tables, or charts of numbers given inline.",
                tags=["sql", "analytics", "charts", "amino acids"],
                examples=["Compare the average amino acid score of plant and animal foods as a bar chart",
                          "Plot protein g/100 g: soy 36.5, lentil 24.6, pea 23.1"],
            ),
        ],
        supported_interfaces=[
            AgentInterface(protocol_binding="JSONRPC", protocol_version="1.0", url=f"{base_url}/a2a/jsonrpc"),
            AgentInterface(protocol_binding="JSONRPC", protocol_version="0.3", url=f"{base_url}/a2a/jsonrpc"),
            AgentInterface(protocol_binding="HTTP+JSON", protocol_version="1.0", url=f"{base_url}/a2a/rest"),
        ],
    )


def _structured(result: dict) -> dict:
    out_guard = (result.get("guardrails") or {}).get("output") or {}
    return {
        "agents": result.get("sectors"),
        "interpreted_question": result.get("standalone_question"),
        "sources": [{k: s.get(k) for k in ("n", "title", "year", "section", "doi", "url")} for s in result.get("sources") or []],
        "papers": [{k: p.get(k) for k in ("title", "authors", "year", "journal", "doi", "url")} for p in result.get("papers") or []],
        "sql": result.get("sql"),
        "table_preview": (result.get("table_preview") or [])[:20],
        "graph_findings": result.get("findings"),
        "guardrail_verdict": out_guard.get("verdict"),
        "guardrail_warnings": out_guard.get("warnings", []),
        "blocked": bool(result.get("blocked")),
    }


def _ask(question: str, thread_id: str) -> dict:
    from graph.orchestrator import ask  # heavy import: keep it off the event loop

    return ask(question, thread_id)


def warm_up() -> None:
    """Load models, indexes and the compiled graph before the first task arrives."""
    from graph.orchestrator import get_graph
    from knowledge_graph.query import load_graph
    from llm.llm_factory import get_embeddings
    from vectorstore.hybrid_retriever import retrieve_with_papers

    get_graph()
    load_graph()
    get_embeddings().embed_query("warm up")
    retrieve_with_papers("plant protein functionality", k=1)
    logger.info("A2A agent warmed up.")


def _json_part(obj: dict) -> Part:
    """A2A data parts are protobuf Values; convert via a JSON round trip (dates etc. become strings)."""
    return Part(data=json_format.ParseDict(json.loads(json.dumps(obj, default=str)), struct_pb2.Value()),
                media_type="application/json")


HEARTBEAT_SECONDS = 3  # below common client read timeouts (httpx default: 5 s)


class ResearchAgentExecutor(AgentExecutor):
    """Bridges A2A tasks to graph.orchestrator.ask()."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        if not context.message or not context.task_id or not context.context_id:
            return
        await event_queue.enqueue_event(Task(
            id=context.task_id, context_id=context.context_id,
            status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED), history=[context.message],
        ))
        updater = TaskUpdater(event_queue=event_queue, task_id=context.task_id, context_id=context.context_id)
        await updater.start_work(message=updater.new_agent_message(parts=[Part(text="Researching...")]))

        question = context.get_user_input().strip()
        try:
            job = asyncio.create_task(asyncio.to_thread(_ask, question, f"a2a-{context.context_id}"))
            while True:  # heartbeat keeps streaming clients from timing out on slow models
                done, _ = await asyncio.wait({job}, timeout=HEARTBEAT_SECONDS)
                if done:
                    break
                await updater.start_work(message=updater.new_agent_message(parts=[Part(text="Still working...")]))
            result = job.result()
        except Exception as e:  # noqa: BLE001
            logger.exception("A2A task failed")
            await updater.failed(message=updater.new_agent_message(parts=[Part(text=f"Internal error: {e}")]))
            return

        await updater.add_artifact(parts=[Part(text=str(result.get("answer", "")))], name="answer")
        await updater.add_artifact(parts=[_json_part(_structured(result))], name="details")
        plot_path = (result.get("plot") or {}).get("file_path")
        if plot_path and Path(plot_path).exists():
            await updater.add_artifact(
                parts=[Part(raw=Path(plot_path).read_bytes(), media_type="image/png", filename=Path(plot_path).name)],
                name="chart", last_chunk=True,
            )
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue=event_queue, task_id=context.task_id, context_id=context.context_id)
        await updater.cancel()


def build_app(base_url: str | None = None) -> Starlette:
    base_url = base_url or f"http://{settings.a2a_host}:{settings.a2a_port}"
    card = build_agent_card(base_url)
    handler = DefaultRequestHandler(agent_executor=ResearchAgentExecutor(), task_store=InMemoryTaskStore(),
                                    agent_card=card)
    routes = [
        *create_agent_card_routes(agent_card=card),
        *create_jsonrpc_routes(request_handler=handler, rpc_url="/a2a/jsonrpc", enable_v0_3_compat=True),
        *create_rest_routes(request_handler=handler, path_prefix="/a2a/rest"),
    ]
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app):
        await asyncio.to_thread(warm_up)
        yield

    return Starlette(routes=routes, lifespan=lifespan)


def main() -> None:
    uvicorn.run(build_app(), host=settings.a2a_host, port=settings.a2a_port, log_level="info")


if __name__ == "__main__":
    main()
