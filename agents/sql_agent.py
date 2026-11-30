"""
Structured data & analytics agent:
  1. Translates the question into SQL (plus an optional declarative chart spec) in one call.
  2. Executes it safely via database.db_manager.run_sql; on failure, feeds the database
     error back to the model and retries (self-correction), up to SQL_MAX_RETRIES.
  3. Renders the chart from the spec (no model-written code is executed).
  4. Summarises the result in plain language using only numbers from the result.
"""
from __future__ import annotations

import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import settings
from database.db_manager import UnsafeSQLError, get_schema_description, run_sql
from llm.llm_factory import get_chat_llm
from llm.structured import invoke_json
from utils.plotting import ChartSpecError, render_chart

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

SQL_GEN_SYSTEM_PROMPT = """You are an expert {dialect} SQL analyst for a food-science research team.
Write ONE {dialect} SELECT query that answers the question using only these tables/columns:

{schema}

Rules: use exact table/column names; quote string values exactly as listed in "values";
use LIKE with % for partial food names; give computed columns short snake_case aliases;
only add WHERE filters the question explicitly asks for; prefer a single table when it has
all the needed columns; never write INSERT/UPDATE/DELETE/DROP/ALTER.

If the question asks for or implies a chart (plot, chart, graph, compare visually, trend,
distribution), set "needs_plot": true and describe the chart using the SELECT's output
column names. chart_type is one of: bar, barh, grouped_bar, stacked_bar, line, scatter, box, hist, pie.

Reply with JSON only:
{{"sql": "<SELECT ...>", "needs_plot": true|false,
  "chart": {{"chart_type": "bar", "x": "<column>", "y": ["<numeric column>"], "hue": null,
            "title": "<short title>", "sort": "desc"|"asc"|null}}}}
"""

SUMMARY_SYSTEM_PROMPT = """You are a data analyst for food scientists. Given a question, the SQL that
was run and the result rows, answer in 2-4 sentences. Use ONLY numbers that appear in the
result rows (you may round them). Mention units when the column name implies them
(e.g. _g_per_100g, _mg_per_g_protein). Do not speculate beyond the data.
"""


def _generate(query: str, schema: str, feedback: list[str]) -> dict:
    prompt = SQL_GEN_SYSTEM_PROMPT.format(dialect=settings.sql_dialect, schema=schema)
    user = query
    if feedback:
        user += "\n\nPrevious attempts failed:\n" + "\n".join(feedback) + "\nWrite a corrected query."
    data = invoke_json(prompt, user)
    if not isinstance(data.get("sql"), str) or not data["sql"].strip():
        raise ValueError(f"model returned no SQL: {str(data)[:200]}")
    return data


_MISSING_COL = re.compile(r"no such column: (?:\w+\.)?(\w+)|column \"?(?:\w+\.)?(\w+)\"? does not exist|Unknown column '(?:\w+\.)?(\w+)'", re.I)
_MISSING_TABLE = re.compile(r"no such table: (\w+)|relation \"(\w+)\" does not exist|Table '[\w.]*?(\w+)' doesn't exist", re.I)


def _error_hint(error: str, sql: str | None) -> str:
    """Turn a database error into a concrete fix the model can apply (helps small models a lot)."""
    import sqlglot
    from sqlalchemy import inspect

    from database.db_manager import get_readonly_engine, list_tables

    inspector = inspect(get_readonly_engine())
    columns_of = {t: {c["name"] for c in inspector.get_columns(t)} for t in list_tables()}
    hints = []

    m = _MISSING_TABLE.search(error)
    if m:
        hints.append(f"Valid tables are: {', '.join(columns_of)}.")
    m = _MISSING_COL.search(error)
    if m:
        col = next(g for g in m.groups() if g)
        owners = [t for t, cols in columns_of.items() if col in cols]
        hints.append(f"Column {col} exists only in: {', '.join(owners)}." if owners
                     else f"There is no column named {col}; use only columns listed in the schema.")
    if "ambiguous" in error.lower():
        hints.append("Prefix every column with its table name, or avoid the JOIN.")

    # Which single table already has every column the query references?
    try:
        tree = sqlglot.parse_one(sql or "", read="sqlite")
        aliases = {a.alias for a in tree.find_all(sqlglot.exp.Alias)}
        referenced = {c.name for c in tree.find_all(sqlglot.exp.Column)} - aliases
        complete = [t for t, cols in columns_of.items() if referenced and referenced <= cols]
        if complete and len({t.name for t in tree.find_all(sqlglot.exp.Table)}) > 1:
            hints.append(f"Table {complete[0]} alone contains all needed columns "
                         f"({', '.join(sorted(referenced))}); query only that table, without a JOIN.")
    except Exception:  # noqa: BLE001
        pass
    return ("Hint: " + " ".join(hints)) if hints else ""


def _table_markdown(df, max_rows: int = 15) -> str:
    view = df.head(max_rows)
    header = "| " + " | ".join(str(c) for c in view.columns) + " |"
    sep = "| " + " | ".join("---" for _ in view.columns) + " |"
    rows = ["| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r) + " |"
            for r in view.itertuples(index=False)]
    more = f"\n\n({len(df) - max_rows} more rows not shown)" if len(df) > max_rows else ""
    return "\n".join([header, sep, *rows]) + more


def _summarize(query: str, sql: str, df) -> str:
    """LLM summary, verified against the data; falls back to the actual rows if numbers don't match."""
    from guardrails.output_guard import check_numbers

    preview = df.head(30).to_string(index=False)
    rows = df.head(50).to_dict(orient="records")
    llm = get_chat_llm(temperature=0.1)
    messages = [
        SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
        HumanMessage(content=f"Question: {query}\nSQL: {sql}\nResult rows:\n{preview}"),
    ]
    for _ in range(2):
        text = str(llm.invoke(messages).content).strip()
        bad = check_numbers(text, rows)
        if not bad:
            return text
        logger.info("Summary used numbers not in the result (%s); retrying.", bad)
        messages.append(HumanMessage(content=f"These numbers are not in the result rows: {', '.join(bad)}. "
                                             "Rewrite the answer using only numbers from the rows."))
    return f"The query returned {len(df)} row(s):\n\n{_table_markdown(df)}"


def run_sql_agent(query: str) -> dict:
    schema = get_schema_description()
    feedback: list[str] = []
    gen: dict = {}
    sql = None
    df = None
    for attempt in range(settings.sql_max_retries + 1):
        try:
            gen = _generate(query, schema, feedback)
            sql = gen["sql"].strip()
            df = run_sql(sql)
            if df.empty and attempt < settings.sql_max_retries:
                feedback.append(f"SQL: {sql}\nResult: 0 rows (check filters and exact string values).")
                continue
            break
        except UnsafeSQLError as e:
            feedback.append(f"SQL: {sql}\nRejected for safety: {e}")
        except Exception as e:  # noqa: BLE001
            err = str(e).splitlines()[0][:300]
            feedback.append(f"SQL: {sql}\nError: {err}\n{_error_hint(err, sql)}".strip())
        logger.info("SQL attempt %d failed: %s", attempt + 1, feedback[-1])

    if df is None:
        return {
            "answer": "I couldn't build a working SQL query for that question. "
                      f"Last error: {feedback[-1] if feedback else 'unknown'}",
            "sql": sql, "sector": "sql", "error": True, "attempts": len(feedback),
        }

    df_preview = df.head(30).to_string(index=False)
    result = {
        "answer": _summarize(query, sql, df) if not df.empty else "The query returned no rows.",
        "sql": sql,
        "attempts": len(feedback) + 1,
        "row_count": len(df),
        "columns": [str(c) for c in df.columns],
        "table_preview": df.head(50).to_dict(orient="records"),
        "contexts": [df_preview],
        "sector": "sql",
        "plot": None,
    }

    if gen.get("needs_plot") and not df.empty:
        try:
            result["plot"] = render_chart(df, gen.get("chart"), question=query)
        except ChartSpecError as e:
            logger.warning("Chart rendering failed: %s", e)
            result["plot_error"] = str(e)
    return result
