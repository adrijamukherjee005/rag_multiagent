"""
SQLAlchemy engines + safe SQL execution helpers for the structured-data agent.

Safety measures in `run_sql` (defence in depth):
  1. sqlglot parses the statement; exactly one statement is allowed.
  2. Unless ALLOW_WRITE_SQL=true, the top-level statement must be a read query
     (SELECT / WITH / UNION / INTERSECT / EXCEPT) and the whole AST is scanned for any
     write, DDL, ATTACH/PRAGMA or file-access node or function.
  3. The row count is capped at SQL_ROW_LIMIT by editing the AST's LIMIT clause.
  4. Agent queries run on a separate *read-only* connection enforced by the database
     itself (SQLite `query_only`, Postgres/MySQL read-only transactions), so even a
     validator bypass cannot modify data. Ingestion uses the normal writer engine.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import pandas as pd
import sqlglot
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlglot import exp

from config.settings import settings

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

_READ_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)
_WRITE_NODES = tuple(
    getattr(exp, name) for name in (
        "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Merge", "Command",
        "TruncateTable", "Pragma", "Attach", "Detach", "Grant", "Revoke", "Copy", "Into",
        "LoadData", "Set", "Use", "Transaction", "Commit", "Rollback",
    ) if hasattr(exp, name)
)
_FORBIDDEN_FUNCTIONS = {
    "load_extension", "readfile", "writefile", "edit", "fts3_tokenizer",
    "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "lo_import", "lo_export",
    "dblink", "load_file", "sleep", "pg_sleep", "benchmark",
}


class UnsafeSQLError(Exception):
    pass


def _glot_dialect() -> str:
    return {"postgresql": "postgres"}.get(settings.sql_dialect, settings.sql_dialect)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Writer engine (ingestion only)."""
    return create_engine(settings.sqlalchemy_url(), pool_pre_ping=True)


@lru_cache(maxsize=1)
def get_readonly_engine() -> Engine:
    """Engine whose every connection is read-only at the database level."""
    engine = create_engine(settings.sqlalchemy_url(), pool_pre_ping=True)
    if settings.allow_write_sql:
        return engine

    @event.listens_for(engine, "connect")
    def _set_read_only(dbapi_conn, _record):  # noqa: ANN001
        cur = dbapi_conn.cursor()
        if settings.sql_dialect == "sqlite":
            cur.execute("PRAGMA query_only = ON")
        elif settings.sql_dialect == "postgresql":
            cur.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        elif settings.sql_dialect == "mysql":
            cur.execute("SET SESSION TRANSACTION READ ONLY")
        cur.close()

    return engine


def _distinct_values(conn, table: str, column: str, limit: int = 12) -> list[str] | None:
    q = text(f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL LIMIT {limit + 1}') \
        if settings.sql_dialect != "mysql" else \
        text(f"SELECT DISTINCT `{column}` FROM `{table}` WHERE `{column}` IS NOT NULL LIMIT {limit + 1}")
    vals = [str(r[0]) for r in conn.execute(q).fetchall()]
    return vals if len(vals) <= limit else None


_schema_cache: tuple[str, str] | None = None


def get_schema_description() -> str:
    """LLM-readable schema: tables, row counts, columns with types, and categorical values."""
    global _schema_cache
    from ingestion.versioning import current_data_version

    version = current_data_version()
    if _schema_cache and _schema_cache[0] == version:
        return _schema_cache[1]

    engine = get_readonly_engine()
    inspector = inspect(engine)
    lines = []
    with engine.connect() as conn:
        for table_name in inspector.get_table_names():
            cols = inspector.get_columns(table_name)
            try:
                n = conn.execute(text(f'SELECT COUNT(*) FROM "{table_name}"')).scalar()
            except Exception:  # noqa: BLE001
                n = "?"
            lines.append(f"TABLE {table_name} ({n} rows)")
            for c in cols:
                ctype = str(c["type"])
                desc = f"  - {c['name']} ({ctype})"
                if any(t in ctype.upper() for t in ("TEXT", "CHAR", "VARCHAR", "STRING")):
                    try:
                        vals = _distinct_values(conn, table_name, c["name"])
                        if vals:
                            desc += f" values: {', '.join(repr(v) for v in vals)}"
                    except Exception:  # noqa: BLE001
                        pass
                lines.append(desc)
    result = "\n".join(lines) if lines else "No tables found. Run ingestion.excel_to_sql to load data first."
    _schema_cache = (version, result)
    return result


def _validate_sql(sql: str) -> exp.Expression:
    try:
        statements = [s for s in sqlglot.parse(sql, read=_glot_dialect()) if s is not None]
    except Exception as e:  # noqa: BLE001
        raise UnsafeSQLError(f"Could not parse SQL: {e}") from e

    if len(statements) != 1:
        raise UnsafeSQLError("Only a single SQL statement is permitted per query.")
    stmt = statements[0]

    if not settings.allow_write_sql:
        if not isinstance(stmt, _READ_ROOTS):
            raise UnsafeSQLError(
                f"Only read queries (SELECT/WITH/UNION) are permitted (got: {stmt.key}). "
                "Set ALLOW_WRITE_SQL=true in .env to allow writes."
            )
        for node in stmt.walk():
            if isinstance(node, _WRITE_NODES):
                raise UnsafeSQLError(f"Disallowed operation inside query: {node.key}")
            if isinstance(node, (exp.Anonymous, exp.Func)):
                fname = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
                if fname in _FORBIDDEN_FUNCTIONS:
                    raise UnsafeSQLError(f"Disallowed function: {fname}")
    return stmt


def _apply_limit(stmt: exp.Expression) -> str:
    """Cap the outermost LIMIT at SQL_ROW_LIMIT (add one if missing)."""
    cap = settings.sql_row_limit
    limit = stmt.args.get("limit")
    if limit is not None:
        try:
            current = int(limit.expression.name) if limit.expression is not None else None
        except (TypeError, ValueError):
            current = None
        if current is not None and current <= cap:
            return stmt.sql(dialect=_glot_dialect())
    return stmt.limit(cap, copy=True).sql(dialect=_glot_dialect())


def run_sql(sql: str, enforce_limit: bool = True) -> pd.DataFrame:
    """Validates and executes a SQL statement, returning results as a DataFrame."""
    stmt = _validate_sql(sql)
    final_sql = _apply_limit(stmt) if (enforce_limit and not settings.allow_write_sql) else sql

    logger.info("Executing SQL: %s", final_sql)
    engine = get_readonly_engine()
    with engine.connect() as conn:
        # exec_driver_sql: no bind-parameter parsing, so literals like '10:30' are safe
        result = conn.exec_driver_sql(final_sql)
        if result.returns_rows:
            df = pd.DataFrame(result.fetchall(), columns=list(result.keys()))
        else:
            conn.commit()
            df = pd.DataFrame({"rows_affected": [result.rowcount]})
    return df


def list_tables() -> list[str]:
    return inspect(get_readonly_engine()).get_table_names()
