"""
Streamlit research workspace for the food-protein multi-agent RAG assistant.

Run:
    streamlit run app.py

All reasoning (guardrails, memory, planning, agents, synthesis) lives in
graph.orchestrator.ask(); this file is the researcher-facing surface over it:
chat, matching papers, charts, data, knowledge-graph view, guardrail report, and
adding papers / spreadsheets to the library.
"""
from __future__ import annotations

import html
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import settings

st.set_page_config(
    page_title="Food Protein Research Assistant",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------- styling
#   papers/RAG -> indigo   data/SQL -> teal   graph -> violet   cache -> amber
#   guardrail -> rose      neutral -> slate
st.markdown(
    """
    <style>
      :root {
        --bg:#f5f7fb; --surface:#ffffff; --line:#e6eaf2;
        --ink:#1c2333; --muted:#69758f;
        --indigo:#5b6cdd; --indigo-soft:#eef0fd;
        --teal:#12988a;   --teal-soft:#e7f6f3;
        --violet:#7c4dbd; --violet-soft:#f3eefb;
        --amber:#c8891b;  --amber-soft:#fdf3e2;
        --slate:#64748b;  --slate-soft:#eef1f6;
        --rose:#d6456b;   --rose-soft:#fdeef2;
        --green:#2f855a;  --green-soft:#e8f5ee;
      }
      .stApp { background:var(--bg); color:var(--ink); }
      .block-container { padding-top:4.5rem; max-width:1180px; }
      div[class*="st-key-ex-"] button { justify-content:flex-start; text-align:left; min-height:3.1rem; }
      div[class*="st-key-ex-"] button p { white-space:normal; text-align:left; }
      div[class*="st-key-ex-"] button > div { width:100%; justify-content:flex-start; }

      .hero { background:var(--surface); border:1px solid var(--line); border-radius:18px;
              padding:1.4rem 1.6rem; margin:0 0 1.1rem; box-shadow:0 1px 2px rgba(28,35,51,.04); }
      .hero h1 { margin:0; font-size:1.65rem; font-weight:700; letter-spacing:-.3px; color:var(--ink); padding:0; }
      .hero .sub { margin:.45rem 0 0; color:var(--muted); font-size:.95rem; line-height:1.5; }
      .hero .pill-row { margin-top:.85rem; display:flex; flex-wrap:wrap; gap:.4rem; }
      .pill { display:inline-block; padding:.2rem .65rem; border-radius:999px; font-size:.74rem;
              font-weight:600; border:1px solid transparent; }

      .bubble-user { background:var(--indigo); color:#fff; padding:.7rem 1rem;
                     border-radius:16px 16px 5px 16px; margin:.9rem 0 .5rem auto;
                     max-width:72%; width:fit-content; box-shadow:0 1px 2px rgba(91,108,221,.25);
                     white-space:pre-wrap; }

      /* answer cards: keyed st.container(key="ans-<sector>-<id>") */
      div[class*="st-key-ans-"] { background:var(--surface); border:1px solid var(--line);
             border-left:4px solid var(--slate); border-radius:6px 16px 16px 6px;
             padding:.95rem 1.15rem .4rem; box-shadow:0 1px 2px rgba(28,35,51,.05); }
      div[class*="st-key-ans-rag"], div[class*="st-key-ans-multi"] { border-left-color:var(--indigo); }
      div[class*="st-key-ans-sql"], div[class*="st-key-ans-viz"] { border-left-color:var(--teal); }
      div[class*="st-key-ans-graph"] { border-left-color:var(--violet); }
      div[class*="st-key-ans-cache"] { border-left-color:var(--amber); }
      div[class*="st-key-ans-guardrail"], div[class*="st-key-ans-error"] { border-left-color:var(--rose); }

      .chip { display:inline-block; padding:.16rem .6rem; border-radius:999px; font-size:.72rem;
              font-weight:700; letter-spacing:.2px; margin:0 .35rem .45rem 0; border:1px solid transparent; }
      .chip-rag    { background:var(--indigo-soft); color:#3a49b8; border-color:#d7dcfb; }
      .chip-sql, .chip-viz { background:var(--teal-soft); color:#0d7d71; border-color:#c8ebe5; }
      .chip-graph  { background:var(--violet-soft); color:#5f3a99; border-color:#e2d6f5; }
      .chip-cache  { background:var(--amber-soft); color:#9a6712; border-color:#f3e0bb; }
      .chip-slate, .chip-meta { background:var(--slate-soft); color:#55627a; border-color:#dde3ec; }
      .chip-guardrail, .chip-rose, .chip-error { background:var(--rose-soft); color:#b23557; border-color:#f7d3dc; }
      .chip-pass   { background:var(--green-soft); color:#276749; border-color:#c9e8d6; }
      .chip-warn   { background:var(--amber-soft); color:#9a6712; border-color:#f3e0bb; }

      .meta { color:var(--muted); font-size:.78rem; margin:.35rem 0 .2rem; }
      .warnbox { background:var(--amber-soft); border:1px solid #f3e0bb; color:#7a5310; border-radius:10px;
                 padding:.5rem .75rem; font-size:.82rem; margin:.5rem 0 .2rem; }
      .paper { border:1px solid var(--line); border-radius:12px; padding:.7rem .9rem; margin:.45rem 0;
               background:var(--surface); }
      .paper .t { font-weight:650; color:var(--ink); line-height:1.35; }
      .paper .t a { color:var(--ink); text-decoration:none; }
      .paper .t a:hover { color:var(--indigo); text-decoration:underline; }
      .paper .m { color:var(--muted); font-size:.8rem; margin-top:.2rem; }
      .src { display:inline-block; background:var(--slate-soft); border:1px solid var(--line); color:#55627a;
             padding:.12rem .55rem; border-radius:8px; font-size:.76rem; margin:.25rem .25rem 0 0; }
      .bar { height:6px; background:var(--slate-soft); border-radius:99px; overflow:hidden; margin-top:.45rem; }
      .bar span { display:block; height:100%; background:var(--indigo); border-radius:99px; }

      section[data-testid="stSidebar"] { background:var(--surface); border-right:1px solid var(--line); }
      .side-label { font-size:.72rem; font-weight:700; letter-spacing:.6px; text-transform:uppercase;
                    color:var(--muted); margin:.2rem 0 .45rem; }
      .stat-row { display:grid; grid-template-columns:repeat(3, 1fr); gap:.45rem; margin-bottom:.4rem; }
      .stat { background:var(--slate-soft); border-radius:10px; padding:.45rem .5rem; text-align:center; }
      .stat b { display:block; font-size:1.05rem; color:var(--ink); }
      .stat span { font-size:.68rem; color:var(--muted); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("thread_id", settings.default_thread_id)
ss.setdefault("messages", [])
ss.setdefault("sessions", {settings.default_thread_id: "New conversation"})
ss.setdefault("history_loaded_for", None)
ss.setdefault("pending_query", None)


def ask(query: str, thread_id: str) -> dict:
    from graph.orchestrator import ask as _ask

    return _ask(query, thread_id=thread_id)


def load_history(thread_id: str) -> list[dict]:
    """Rebuild the on-screen chat from the persistent chat store."""
    from memory.chat_store import load_thread

    out = []
    for row in load_thread(thread_id):
        if row["role"] == "user":
            out.append({"role": "user", "content": row["content"]})
        else:
            meta = row["meta"] or {"answer": row["content"]}
            out.append({"role": "assistant", "content": row["content"],
                        "meta": {"result": meta, "latency": meta.get("_latency", 0.0)}})
    return out


if ss.history_loaded_for is None:
    from memory.chat_store import list_threads

    threads = list_threads()
    for t in threads:
        ss.sessions.setdefault(t["thread_id"], t["title"])
    if threads:  # reopen the most recently active thread
        ss.thread_id = threads[0]["thread_id"]
    ss.sessions.setdefault(ss.thread_id, "New conversation")
    ss.messages = load_history(ss.thread_id)
    ss.history_loaded_for = ss.thread_id


@st.cache_data(show_spinner=False)
def library_stats(version: str) -> dict:  # noqa: ARG001 - version is the cache key
    from database.db_manager import list_tables
    from knowledge_graph.query import stats
    from vectorstore.chroma_store import get_document_collection

    kg = stats()
    return {"papers": kg["papers"], "chunks": get_document_collection().count(), "entities": kg["entities"],
            "relations": kg["relations"], "tables": list_tables()}


# ---------------------------------------------------------------- rendering helpers
LABELS = {"rag": "Papers", "sql": "Data / SQL", "graph": "Knowledge graph", "viz": "Your data",
          "cache": "Memory cache", "guardrail": "Blocked by guardrail", "meta": "Assistant", "error": "Error"}


def _primary(result: dict) -> str:
    if result.get("from_cache") or result.get("_cache_similarity"):
        return "cache"
    if result.get("blocked"):
        return "guardrail"
    s = result.get("sector")
    return s if s in ("rag", "sql", "graph", "viz", "multi", "meta") else "error"


def _chips(result: dict) -> str:
    chips = []
    if result.get("from_cache") or result.get("_cache_similarity"):
        chips.append(f'<span class="chip chip-cache">Memory cache · similarity {result.get("_cache_similarity", 1):.2f}</span>')
    for s in result.get("sectors") or [result.get("sector")]:
        if s:
            chips.append(f'<span class="chip chip-{html.escape(s)}">{html.escape(LABELS.get(s, s))}</span>')
    verdict = (((result.get("guardrails") or {}).get("output")) or {}).get("verdict")
    if verdict == "pass":
        chips.append('<span class="chip chip-pass">Guardrails passed</span>')
    elif verdict == "warn":
        chips.append('<span class="chip chip-warn">Check sources</span>')
    return "".join(chips)


def _paper_card(p: dict) -> str:
    title = html.escape(p.get("title") or p.get("source") or "Untitled")
    url = p.get("url") or (f"https://doi.org/{p['doi']}" if p.get("doi") else "")
    title_html = f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{title}</a>' if url else title
    bits = [p.get("authors"), p.get("journal"), str(p["year"]) if p.get("year") else None]
    meta = " · ".join(html.escape(b) for b in bits if b)
    extra = ""
    if p.get("matched_sections"):
        extra += "".join(f'<span class="src">{html.escape(s[:60])}</span>' for s in p["matched_sections"][:3])
    if p.get("matched_entities"):
        extra += "".join(f'<span class="src">{html.escape(e)}</span>' for e in p["matched_entities"][:4])
    bar = ""
    if isinstance(p.get("relevance"), (int, float)):
        pct = max(0, min(100, round(p["relevance"] * 100)))
        bar = f'<div class="bar" title="relevance {pct}%"><span style="width:{pct}%"></span></div>'
    return f'<div class="paper"><div class="t">{title_html}</div><div class="m">{meta}</div>{extra}{bar}</div>'


def _show_plot(plot: dict) -> None:
    if plot.get("data_uri"):
        st.image(plot["data_uri"])
    elif plot.get("file_path") and Path(plot["file_path"]).exists():
        st.image(plot["file_path"])
    elif plot.get("file_path"):
        st.caption(f"(chart file no longer exists: {plot['file_path']})")
    if plot.get("file_path"):
        st.caption(f"Saved to {plot['file_path']}")


def _guardrail_tab(result: dict) -> None:
    g = result.get("guardrails") or {}
    inp, out = g.get("input") or {}, g.get("output") or {}
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Layer 1 · input**")
        st.caption(f"Category: {inp.get('category', 'n/a')}")
        for c in inp.get("checks", []):
            mark = "✅" if c.get("passed") else "⛔"
            detail = c.get("reason") or (("masked PII" if c.get("masked") else "") if c["check"] == "pii_masking" else "")
            st.markdown(f"{mark} `{c['check']}` {html.escape(str(detail))}")
    with c2:
        st.markdown("**Layer 2 · output**")
        st.caption(f"Verdict: {out.get('verdict', 'n/a')}")
        for c in out.get("checks", []):
            mark = "✅" if c.get("passed") else "⚠️"
            detail = f"score {c['score']}" if c.get("score") is not None else ""
            if c.get("removed"):
                detail += f" removed {', '.join(c['removed'])}"
            if c.get("unmatched"):
                detail += f" unmatched {', '.join(c['unmatched'])}"
            st.markdown(f"{mark} `{c['check']}` {html.escape(detail)}")


def _render_answer(result: dict, latency: float, key: str) -> None:
    sector = _primary(result)
    st.markdown(_chips(result), unsafe_allow_html=True)
    with st.container(key=f"ans-{sector}-{key}"):
        st.markdown(result.get("answer") or "(no answer)")  # model text: rendered as Markdown, never as HTML

    warnings = (((result.get("guardrails") or {}).get("output")) or {}).get("warnings") or []
    if warnings:
        st.markdown('<div class="warnbox">' + "<br>".join("⚠ " + html.escape(w) for w in warnings) + "</div>",
                    unsafe_allow_html=True)

    tabs_spec = []
    if result.get("papers"):
        tabs_spec.append(("Papers", "papers"))
    if result.get("sources") or result.get("evidence"):
        tabs_spec.append(("Sources", "sources"))
    if result.get("plot"):
        tabs_spec.append(("Chart", "chart"))
    if result.get("table_preview") or result.get("sql"):
        tabs_spec.append(("Data", "data"))
    if result.get("graph_dot") or result.get("findings"):
        tabs_spec.append(("Knowledge graph", "graph"))
    if result.get("guardrails"):
        tabs_spec.append(("Guardrails", "guard"))
    tabs_spec.append(("Trace", "trace"))

    with st.expander("Details", expanded=bool(result.get("plot")) and not result.get("from_cache")):
        tabs = st.tabs([t for t, _ in tabs_spec])
        for tab, (_, kind) in zip(tabs, tabs_spec):
            with tab:
                if kind == "papers":
                    st.caption("Papers in the library that best match the question")
                    st.markdown("".join(_paper_card(p) for p in result["papers"]), unsafe_allow_html=True)
                elif kind == "sources":
                    for s in result.get("sources") or []:
                        st.markdown(f"**[{s.get('n')}]** {s.get('title') or s.get('source')} "
                                    f"({s.get('year') or 'n.d.'}) · _{s.get('section') or s.get('location') or ''}_")
                    for ev in result.get("evidence") or []:
                        st.markdown(f"**[E{ev.get('n')}]** _{ev.get('title') or ev.get('paper_id')}_: {ev.get('sentence')}")
                elif kind == "chart":
                    _show_plot(result["plot"])
                elif kind == "data":
                    if result.get("sql"):
                        st.caption(f"SQL executed{' after ' + str(result['attempts']) + ' attempts' if (result.get('attempts') or 1) > 1 else ''}")
                        st.code(result["sql"], language="sql")
                    if result.get("table_preview"):
                        st.dataframe(pd.DataFrame(result["table_preview"]), width="stretch", hide_index=True)
                elif kind == "graph":
                    if result.get("graph_dot"):
                        st.graphviz_chart(result["graph_dot"], width="content")
                        st.caption("Outlined: concepts in your question · line colour: papers mostly report an "
                                   "increase (green), a decrease (red) or neither (grey) · line width: number of "
                                   "papers · hover for details")
                    if result.get("findings"):
                        st.caption("Concepts linked to every entity in the question (supporting papers)")
                        rows = [{"concept": f["entity"], "type": f["type"].replace("_", " "),
                                 "papers": f["support_papers"],
                                 "links": "; ".join(f"{l['relation']} {l['with']} (+{l['positive']}/-{l['negative']})"
                                                    for l in f["links"])} for f in result["findings"]]
                        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                elif kind == "guard":
                    _guardrail_tab(result)
                elif kind == "trace":
                    plan = result.get("plan") or {}
                    if result.get("standalone_question"):
                        st.markdown(f"**Interpreted question:** {result['standalone_question']}")
                    if plan:
                        st.markdown(f"**Plan:** {', '.join(plan.get('agents', []))} ({plan.get('source')}): "
                                    f"{plan.get('reasoning') or ''}")
                    for o in result.get("agent_outputs") or []:
                        st.markdown(f"- `{o.get('sector')}` agent: {o.get('_agent_latency', '?')} s"
                                    + (f" · error: {o['agent_error']}" if o.get("agent_error") else ""))
                    if result.get("synthesis"):
                        st.markdown(f"**Synthesis:** {result['synthesis']}")
                    if result.get("_cached_query"):
                        st.markdown(f"**Matched cached question:** {result['_cached_query']}")

    note = "served from memory cache" if sector == "cache" else "answered"
    st.markdown(f'<div class="meta">{note} · {latency:.1f}s</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar
def _ingest_uploads(files) -> str:
    from ingestion.document_ingest import SUPPORTED_EXTENSIONS as DOC_EXT
    from ingestion.document_ingest import ingest_path as ingest_docs
    from ingestion.excel_to_sql import SUPPORTED_EXTENSIONS as TAB_EXT
    from ingestion.excel_to_sql import ingest_path as ingest_tables

    msgs = []
    for f in files:
        name = Path(f.name).name
        ext = Path(name).suffix.lower()
        if ext in DOC_EXT:
            dest = Path(settings.documents_dir) / name
            dest.write_bytes(f.getbuffer())
            n = ingest_docs(str(dest))
            msgs.append(f"{name}: {n} chunks" if n else f"{name}: unchanged or no text")
        elif ext in TAB_EXT:
            dest = Path(settings.excel_dir) / name
            dest.write_bytes(f.getbuffer())
            tables = ingest_tables(str(dest))
            msgs.append(f"{name}: tables {', '.join(tables) or 'none'}")
        else:
            msgs.append(f"{name}: unsupported type")
    return " · ".join(msgs)


with st.sidebar:
    st.markdown('<div class="side-label">Conversations</div>', unsafe_allow_html=True)
    titles = list(ss.sessions.values())
    items = [(tid, f"{t} · {tid[-4:]}" if titles.count(t) > 1 else t) for tid, t in ss.sessions.items()]
    labels = [lab for _, lab in items]
    idx = next((i for i, (tid, _) in enumerate(items) if tid == ss.thread_id), 0)
    choice = st.selectbox("Conversation", labels, index=idx, label_visibility="collapsed")
    selected_tid = items[labels.index(choice)][0]
    if selected_tid != ss.thread_id:
        ss.thread_id = selected_tid
        ss.messages = load_history(selected_tid)
        st.rerun()

    c1, c2 = st.columns(2)
    with c1:
        if st.button("New chat", width="stretch"):
            # drop other still-empty conversations instead of piling up placeholders
            for t in [t for t, title in ss.sessions.items() if title == "New conversation"]:
                ss.sessions.pop(t)
            tid = f"chat-{uuid.uuid4().hex[:8]}"
            ss.sessions[tid] = "New conversation"
            ss.thread_id, ss.messages = tid, []
            st.rerun()
    with c2:
        if st.button("Delete", width="stretch", help="Delete this conversation and its memory"):
            from graph.orchestrator import forget_thread

            forget_thread(ss.thread_id)
            ss.sessions.pop(ss.thread_id, None)
            tid = f"chat-{uuid.uuid4().hex[:8]}"
            ss.sessions[tid] = "New conversation"
            ss.thread_id, ss.messages = tid, []
            st.rerun()

    st.divider()
    st.markdown('<div class="side-label">Library</div>', unsafe_allow_html=True)
    from ingestion.versioning import current_data_version

    stats = library_stats(current_data_version())
    st.markdown(
        f'<div class="stat-row"><div class="stat"><b>{stats["papers"]}</b><span>papers</span></div>'
        f'<div class="stat"><b>{stats["entities"]}</b><span>concepts</span></div>'
        f'<div class="stat"><b>{len(stats["tables"])}</b><span>tables</span></div></div>',
        unsafe_allow_html=True,
    )
    with st.expander("Add papers or data"):
        uploads = st.file_uploader(
            "Papers (PDF, JATS XML, DOCX, PPTX, TXT, MD) or data (XLSX, XLS, CSV)",
            type=["pdf", "xml", "docx", "pptx", "txt", "md", "xlsx", "xls", "csv"],
            accept_multiple_files=True,
        )
        if uploads and st.button("Ingest files", width="stretch", type="primary"):
            with st.spinner("Ingesting and rebuilding the knowledge graph..."):
                st.success(_ingest_uploads(uploads))
            library_stats.clear()
        st.markdown("**Fetch open-access papers** (Europe PMC / PubMed Central)")
        epmc_query = st.text_input("Search query", placeholder='"faba bean" AND protein AND gelation')
        epmc_n = st.slider("Papers", 1, 25, 5)
        if epmc_query and st.button("Fetch and ingest", width="stretch"):
            from data_sources.europe_pmc import fetch_topics
            from ingestion.document_ingest import ingest_path as ingest_docs

            with st.spinner("Searching, downloading and ingesting..."):
                saved = fetch_topics({"custom": epmc_query}, epmc_n)
                n = ingest_docs(settings.documents_dir) if saved else 0
            st.success(f"Downloaded {len(saved)} papers, added {n} chunks.")
            library_stats.clear()

    st.divider()
    st.markdown('<div class="side-label">System</div>', unsafe_allow_html=True)
    st.markdown(
        f"- **LLM** · {settings.llm_provider} / `{settings.chat_model_name()}`\n"
        f"- **Retrieval** · {'hybrid BM25 + vector' if settings.hybrid_search else 'vector'}"
        f"{' + rerank' if settings.rerank_enabled else ''}\n"
        f"- **Knowledge graph** · {stats['relations']} relations\n"
        f"- **Guardrails** · {'on' if settings.guardrails_enabled else 'off'}"
        f"{' (rules + model)' if settings.guardrail_llm_check else ' (rules)'}\n"
        f"- **Cache threshold** · {settings.cache_similarity_threshold}"
    )
    with st.expander("How it works"):
        st.markdown(
            "1. **Input guardrail** blocks unsafe, injected or off-topic questions and masks personal data.\n"
            "2. Follow-ups are rewritten into standalone questions using the conversation.\n"
            "3. A near-duplicate question is answered from the **memory cache**.\n"
            "4. The **planner** picks one or more agents (papers, knowledge graph, data/SQL, your numbers), "
            "which run in parallel; their findings are merged.\n"
            "5. The **output guardrail** checks citations, grounding and numbers before you see the answer."
        )

# ---------------------------------------------------------------- main
st.markdown(
    """
    <div class="hero">
      <h1>Food Protein Research Assistant</h1>
      <p class="sub">Ask about plant and animal proteins, food functionality and sustainability. Answers come
      from your paper library with citations, from the literature knowledge graph, and from your data tables,
      with charts when numbers are involved.</p>
      <div class="pill-row">
        <span class="pill" style="background:var(--indigo-soft);color:#3a49b8;border-color:#d7dcfb">Research papers</span>
        <span class="pill" style="background:var(--violet-soft);color:#5f3a99;border-color:#e2d6f5">Knowledge graph</span>
        <span class="pill" style="background:var(--teal-soft);color:#0d7d71;border-color:#c8ebe5">Data &amp; charts</span>
        <span class="pill" style="background:var(--green-soft);color:#276749;border-color:#c9e8d6">Guardrails</span>
        <span class="pill" style="background:var(--amber-soft);color:#9a6712;border-color:#f3e0bb">Memory</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

EXAMPLES = [
    "How does ultrasound treatment change the emulsifying properties of pea protein?",
    "Which processing methods improve the solubility of soy protein?",
    "Compare the average amino acid score of plant and animal foods as a bar chart",
    "Plot protein g per 100 g: soybean 36.5, lentil 24.6, pea 23.1, quinoa 14.1, rice 7.5",
]
if not ss.messages and not ss.pending_query:
    st.caption("Try one of these")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex-{i}", width="stretch"):
            ss.pending_query = ex
            st.rerun()

for i, msg in enumerate(ss.messages):
    if msg["role"] == "user":
        st.markdown(f'<div class="bubble-user">{html.escape(msg["content"])}</div>', unsafe_allow_html=True)
    else:
        _render_answer(msg["meta"]["result"], msg["meta"]["latency"], key=f"h{i}")

query = st.chat_input("Ask a research question, or paste numbers to plot...")
query = query or ss.pending_query
ss.pending_query = None
if query:
    if ss.sessions.get(ss.thread_id) in (None, "New conversation"):
        ss.sessions[ss.thread_id] = query[:42] + ("…" if len(query) > 42 else "")
    ss.messages.append({"role": "user", "content": query})
    st.markdown(f'<div class="bubble-user">{html.escape(query)}</div>', unsafe_allow_html=True)

    with st.spinner("Checking, planning and researching..."):
        t0 = time.perf_counter()
        try:
            result = ask(query, thread_id=ss.thread_id)
        except Exception as e:  # noqa: BLE001
            result = {"answer": f"Something went wrong: {e}", "sector": "error", "sectors": ["error"]}
        latency = time.perf_counter() - t0

    _render_answer(result, latency, key=f"n{len(ss.messages)}")
    ss.messages.append({"role": "assistant", "content": result.get("answer", ""),
                        "meta": {"result": result, "latency": latency}})
