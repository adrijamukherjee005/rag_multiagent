# Food Protein Research Assistant (multi-agent RAG)

A research assistant for food scientists working on plant and animal proteins, food functionality and sustainable food.
Researchers store papers and spreadsheets, ask questions in plain language, and get answers grounded in their own library: matching papers with citations, relationships across the literature from a knowledge graph, numeric analysis over their data tables, and charts.

The project goal, from the research brief:

- Focus on food science: plant protein based foods, animal protein replacement, food functionality, sustainability, AlphaFold and protein-structure work, food protein dynamics.
- Papers and Excel data are stored; a researcher asks a question and the multi-agent RAG system retrieves the matching papers and the answer.
- When numeric data is involved (in the tables, or typed into the question) it produces a plot.
- Non-linear retrieval through a knowledge graph, open tools through MCP, agent-to-agent access through A2A, and two layers of guardrails for safety and robustness.

## 1. How it works

```
question
   |
   v
[1] input guardrail ......... rules (injection, harmful intent, PII masking) + model safety/scope check
   |                                                      blocked -> refusal
   v
[2] contextualize ........... follow-ups ("what about its digestibility?") rewritten using thread memory
   |
   v
[3] semantic cache .......... near-duplicate question on the same data version -> cached answer
   |
   v
[4] planner ................. picks 1-3 agents
   |
   +--> rag agent ........... hybrid BM25 + vector search, cross-encoder rerank, cited answer, matching papers
   +--> graph agent ......... knowledge graph: multi-hop findings, typed relations, evidence sentences
   +--> sql agent ........... text-to-SQL with self-correction, chart spec, verified summary
   +--> viz agent ........... numbers typed in the question -> chart
   |        (agents run in parallel: LangGraph fan-out / fan-in)
   v
[5] synthesizer ............. merges findings, must preserve citations (else returns labelled sections)
   |
   v
[6] output guardrail ........ citation integrity, grounding score, numbers-match-data, PII/leak scrub, health note
   |
   v
[7] cache + memory .......... only answers that pass layer 2 are cached; thread history is checkpointed
```

Everything runs through one LangGraph workflow (`graph/orchestrator.py`) and one entry point, `ask(question, thread_id)`, used by the CLI, the Streamlit app, the MCP server and the A2A server.

### Knowledge graph (non-linear retrieval)

`knowledge_graph/` builds a graph from every ingested sentence using a curated food-protein ontology (`knowledge_graph/ontology.py`): protein sources, specific proteins, functional properties, processing methods, applications, analytical and computational methods, and themes such as sustainability.
Two concepts mentioned in the same sentence are linked; the link is typed from the entity types (for example a processing method *modifies* a functional property), carries the supporting papers, counts sentences describing an increase or a decrease, and keeps evidence sentences.
For a question like "Which processing methods improve the solubility of pea protein?" the graph agent finds the concepts linked to *both* pea and solubility, restricted to processing methods, and ranks them by supporting papers.
That multi-hop answer is computed deterministically and shown as a table and a diagram in the UI, so it does not depend on the language model.

### Guardrails (two layers)

Layer 1 (`guardrails/input_guard.py`) runs before anything else.
It blocks prompt injection and system-prompt extraction, blocks high-severity misuse (for example purifying or weaponising plant toxins such as ricin or abrin, which are themselves plant proteins and therefore close to this domain), masks e-mail addresses and phone numbers, and, when `GUARDRAIL_LLM_CHECK=true`, asks the model to classify safety and scope.
Out-of-scope verdicts are overridden when the question clearly matches the domain (ontology entity, data table or inline data), so a small classifier cannot refuse real research questions.

Layer 2 (`guardrails/output_guard.py`) runs on every answer.
It removes citations that point to no source, scores grounding against the retrieved text, checks that numbers in SQL summaries exist in the result rows, scrubs PII and prompt leakage, and adds a research-use note to health claims.
Warnings are shown to the researcher, and flagged answers are never cached.
The SQL agent also uses the numeric check itself: if its summary contains numbers that are not in the data it regenerates once, and otherwise falls back to a table of the actual rows.

### SQL and chart safety

Generated SQL is parsed with sqlglot, must be a single read query, is scanned for any write, DDL, PRAGMA, ATTACH or file-access function, and is capped at `SQL_ROW_LIMIT` rows.
Agent queries run on a separate connection that the database itself keeps read-only.
Charts are drawn from a declarative JSON spec validated against the result columns; no model-written code is executed.

## 2. Project structure

```
rag_multiagent/
├── app.py                     Streamlit research workspace
├── main.py                    CLI (interactive, --query, --clear-cache)
├── config/settings.py         typed settings loaded from .env
├── llm/
│   ├── llm_factory.py         Ollama / Groq / OpenAI-compatible (vLLM Qwen) chat models and embeddings
│   └── structured.py          reliable JSON output from small models
├── agents/
│   ├── planner_agent.py       chooses agents (LLM + deterministic rules)
│   ├── rag_agent.py           paper Q&A with numbered citations and matching papers
│   ├── graph_agent.py         knowledge-graph reasoning
│   ├── sql_agent.py           text-to-SQL, self-correction, charts
│   ├── viz_agent.py           plots numbers typed into the question
│   └── synthesizer.py         fan-in, follow-up rewriting, greeting/help answer
├── guardrails/                input_guard.py (layer 1), output_guard.py (layer 2)
├── knowledge_graph/           ontology.py, builder.py, query.py
├── graph/orchestrator.py      LangGraph workflow
├── memory/                    checkpointer + semantic cache, persistent chat store
├── vectorstore/               ChromaDB, hybrid BM25 + vector retrieval, cross-encoder reranker
├── database/db_manager.py     SQL engines, validation, read-only execution
├── ingestion/                 papers -> chunks (+ graph), Excel/CSV -> SQL tables, data versioning
├── data_sources/              Europe PMC / NCBI PMC paper fetcher, USDA protein dataset builder
├── interfaces/                mcp_server.py, a2a_server.py
├── evaluation/                retrieval_eval.py (fast), ragas_eval.py (LLM-judged), ragas_dataset.json
├── tests/                     offline test suite (pytest)
└── data/                      documents/, excel/, chroma_db/, sqlite/, knowledge_graph/, outputs/
```

## 3. Quickstart (local, Ollama)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # LLM_PROVIDER=ollama, OLLAMA_MODEL=qwen2.5:3b

ollama pull qwen2.5:3b          # small enough for an 8 GB laptop; llama3.1:8b or qwen2.5:7b answer better

# 1. build the research library
python -m data_sources.europe_pmc --per-topic 7      # ~42 open-access papers on the project topics
python -m data_sources.usda_protein                  # plant vs animal protein dataset (USDA FoodData Central)
python -m ingestion.document_ingest                  # papers -> vector store + knowledge graph
python -m ingestion.excel_to_sql                     # spreadsheets -> SQL tables

# 2. use it
streamlit run app.py                                 # research workspace in the browser
python main.py                                       # or the CLI
```

Researchers can also add their own PDFs, JATS XML, DOCX, PPTX, TXT, MD, XLSX and CSV files from the app sidebar, or fetch more open-access papers there with a Europe PMC query.
Re-running ingestion is idempotent: unchanged files are skipped, changed files replace their old chunks, and the answer cache is invalidated automatically.
Use `python -m ingestion.document_ingest --force` after changing ingestion code.

### The bundled data

- **Papers:** open-access full text (JATS XML) from Europe PMC, with NCBI PubMed Central as an automatic fallback when Europe PMC is unavailable. The default topics in `data_sources/europe_pmc.py` cover plant protein functionality, replacing animal protein, sustainability, AlphaFold and structure prediction, food protein molecular dynamics, and plant versus animal protein nutrition.
- **Data:** `protein_sources.xlsx`, built from the public-domain USDA FoodData Central SR Legacy release: protein and macronutrients of 37 plant and animal foods, essential amino acids in mg per g protein, and the amino acid score and limiting amino acid against the FAO/WHO/UNU 2007 adult reference pattern. The score is the chemical score of the raw food, not digestibility-corrected (not PDCAAS or DIAAS).

### Example questions

- How does ultrasound treatment change the emulsifying properties of pea protein?
- Which processing methods improve the solubility of soy protein?
- How is extrusion related to meat analogue texture in the literature?
- Compare the average amino acid score of plant and animal foods as a bar chart
- Which foods have lysine as the limiting amino acid?
- Plot protein g per 100 g: soybean 36.5, lentil 24.6, pea 23.1, quinoa 14.1, rice 7.5
- What about its digestibility? (follow-up)

## 4. Switching models

Only `.env` changes.

- **Groq (API):** `LLM_PROVIDER=groq`, `GROQ_API_KEY=...`, `GROQ_MODEL=llama-3.3-70b-versatile`.
- **Production, Qwen2.5-72B-Instruct on GPUs:** serve it with vLLM (`python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-72B-Instruct --tensor-parallel-size 4 --port 8000`), then set `LLM_PROVIDER=qwen_vllm` and `QWEN_BASE_URL=http://<gpu-host>:8000/v1`.

Embeddings stay local (`sentence-transformers`, BAAI/bge-small-en-v1.5) unless `EMBEDDING_PROVIDER` says otherwise.
Answer quality, planning and synthesis improve substantially with a larger model; the deterministic parts (retrieval, knowledge graph findings, SQL safety, guardrail rules, chart rendering) behave the same with any model.

## 5. MCP server (open tools)

`interfaces/mcp_server.py` exposes the assistant as standard Model Context Protocol tools, so Claude Desktop, Claude Code, IDEs or other agents can use the research library directly.

| Tool | What it does |
| --- | --- |
| `ask_research_question` | full guarded multi-agent pipeline with citations, papers, SQL, charts |
| `search_papers` | retrieval only: matching papers and excerpts, no generated text |
| `explore_knowledge_graph` | multi-hop findings, strongest links, evidence and papers |
| `list_datasets` | tables, columns and categorical values |
| `run_readonly_sql` | validated read-only SQL |
| `plot_numbers` | chart from inline numbers, returned as a PNG |

```bash
python -m interfaces.mcp_server            # stdio
python -m interfaces.mcp_server --http     # streamable HTTP at http://127.0.0.1:3001/mcp
```

Claude Desktop configuration (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "food-protein-research": {
      "command": "/path/to/rag_multiagent/.venv/bin/python",
      "args": ["-m", "interfaces.mcp_server"],
      "cwd": "/path/to/rag_multiagent"
    }
  }
}
```

## 6. A2A server (agent to agent)

`interfaces/a2a_server.py` publishes the assistant as an Agent2Agent protocol agent with three skills (literature Q&A, knowledge graph exploration, data analysis and charts).

```bash
python -m interfaces.a2a_server
# agent card: http://127.0.0.1:41241/.well-known/agent-card.json
# JSON-RPC:   http://127.0.0.1:41241/a2a/jsonrpc   (A2A 1.0, 0.3 compatible)
# REST:       http://127.0.0.1:41241/a2a/rest
```

Each task returns the answer, a JSON part with sources, papers, SQL, graph findings and guardrail verdict, and the chart PNG when there is one.
The A2A `context_id` is the conversation thread, so another agent can ask follow-up questions.
The server warms models at startup and sends a status heartbeat every 3 seconds, so streaming clients do not time out while a slow local model is working.

## 7. Evaluation and tests

```bash
python -m pytest tests                  # offline suite: SQL safety, guardrails, graph, parsing, cache, workflow
python -m evaluation.retrieval_eval     # does the expected paper rank first? (seconds, no LLM)
python -m evaluation.ragas_eval         # RAGAS faithfulness, relevancy, context precision/recall (LLM-judged)
```

`evaluation/ragas_dataset.json` holds eight questions about papers in the bundled library, with reference answers taken from the papers' abstracts.
On the bundled library, retrieval places the expected paper first for all eight questions (hit rate 1.00, MRR 1.00), with and without reranking.
RAGAS scores are model-judged estimates and are most meaningful with a strong judge model.
