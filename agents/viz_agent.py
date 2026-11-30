"""
Inline-data visualisation agent: the researcher types or pastes numbers into the
question ("plot protein content: soy 36, pea 23, rice 7.5" or a small CSV/markdown
table) and gets a chart back, without loading a spreadsheet first.

Parsing is deterministic first (label/value pairs, markdown tables, CSV); the LLM is
only used to extract a table when the format is irregular. Numbers in the summary are
computed from the parsed data, never generated.
"""
from __future__ import annotations

import io
import logging
import re

import pandas as pd

from config.settings import settings
from llm.structured import invoke_json
from utils.plotting import ChartSpecError, render_chart

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

_PLOT_VERB = re.compile(r"\b(plot|chart|graph|visuali[sz]e|draw|bar ?chart|line ?chart|pie|histogram|scatter)\b", re.I)
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
_PAIR = re.compile(
    r"(?P<label>[A-Za-z][A-Za-z0-9 ()'/\-]{0,40}?)\s*[:=]?\s*(?P<val>-?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>%|g/100 ?g|g|mg|kg|kcal|mg/g)?(?=\s*(?:,|;|\n|$|\band\b|\.\s|\)))",
)
_LEADING_NOISE = re.compile(r"^(and|or|with|for|of|the|a|an|vs)\s+", re.I)

EXTRACT_PROMPT = """Extract the data table the user typed into their message.
Reply with JSON only: {"columns": ["<label column>", "<numeric column>", ...],
"rows": [["label", number, ...], ...], "title": "<short chart title>"}
Use only values present in the message. Numbers must be numbers, not strings."""


def _parse_markdown_table(text: str) -> pd.DataFrame | None:
    lines = [l.strip() for l in text.splitlines() if l.strip().startswith("|") and l.count("|") >= 3]
    lines = [l for l in lines if not re.fullmatch(r"\|[\s:|-]+\|", l)]
    if len(lines) < 3:
        return None
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in lines]
    header, body = rows[0], [r for r in rows[1:] if len(r) == len(rows[0])]
    if len(body) < 2:
        return None
    return pd.DataFrame(body, columns=header)


def _parse_csv_block(text: str) -> pd.DataFrame | None:
    lines = [l for l in text.splitlines() if l.count(",") >= 1 or l.count("\t") >= 1]
    if len(lines) < 3:
        return None
    sep = "\t" if all("\t" in l for l in lines) else ","
    counts = {l.count(sep) for l in lines}
    if len(counts) != 1:
        return None
    try:
        df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, skipinitialspace=True)
    except Exception:  # noqa: BLE001
        return None
    return df if len(df) >= 2 else None


def _parse_pairs(text: str) -> pd.DataFrame | None:
    body = text.split(":", 1)[1] if ":" in text and _NUMBER.search(text.split(":", 1)[1] or "") else text
    rows, units = [], set()
    for m in _PAIR.finditer(body):
        label = _LEADING_NOISE.sub("", m.group("label").strip()).strip(" -")
        if not label or _PLOT_VERB.search(label) and len(label.split()) > 3:
            continue
        rows.append((label, float(m.group("val"))))
        if m.group("unit"):
            units.add(m.group("unit"))
    if len(rows) < 2 or len({r[0].lower() for r in rows}) != len(rows):
        return None
    value_col = f"value ({units.pop()})" if len(units) == 1 else "value"
    return pd.DataFrame(rows, columns=["label", value_col])


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        conv = pd.to_numeric(out[c].astype(str).str.replace(r"[,%\s]", "", regex=True), errors="coerce")
        if conv.notna().mean() >= 0.8:
            out[c] = conv
    return out


def parse_inline_data(text: str) -> pd.DataFrame | None:
    for parser in (_parse_markdown_table, _parse_csv_block, _parse_pairs):
        df = parser(text)
        if df is not None:
            df = _coerce_numeric(df)
            if any(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns):
                return df
    return None


def looks_like_inline_data(text: str) -> bool:
    """A plotting request whose data is in the message itself."""
    if not _PLOT_VERB.search(text):
        return False
    return parse_inline_data(text) is not None or len(_NUMBER.findall(text)) >= 4


def _llm_extract(text: str) -> tuple[pd.DataFrame | None, str]:
    try:
        data = invoke_json(EXTRACT_PROMPT, text)
        cols, rows = data.get("columns") or [], data.get("rows") or []
        rows = [r for r in rows if isinstance(r, list) and len(r) == len(cols)]
        if len(cols) >= 2 and len(rows) >= 2:
            return _coerce_numeric(pd.DataFrame(rows, columns=[str(c) for c in cols])), str(data.get("title") or "")
    except Exception as e:  # noqa: BLE001
        logger.warning("Inline data extraction failed: %s", e)
    return None, ""


def _requested_type(text: str) -> str | None:
    t = text.lower()
    for word, ctype in (("pie", "pie"), ("line", "line"), ("scatter", "scatter"), ("histogram", "hist"),
                        ("horizontal", "barh"), ("stacked", "stacked_bar"), ("grouped", "grouped_bar"),
                        ("box", "box"), ("bar", "bar")):
        if re.search(rf"\b{word}", t):
            return ctype
    return None


def _title_from(text: str) -> str:
    head = text.split(":", 1)[0] if ":" in text else text
    head = re.sub(r"^\s*(please\s+)?(can you\s+)?(plot|chart|graph|visuali[sz]e|draw|make|create|show)\s+(me\s+)?(a\s+|an\s+|the\s+)?"
                  r"((bar|line|pie|scatter)\s+)?(chart|graph|plot)?\s*(of|for|showing)?\s*", "", head, flags=re.I)
    return (head.strip().rstrip(".?") or "User-supplied data")[:80].capitalize()


def run_viz_agent(query: str) -> dict:
    df = parse_inline_data(query)
    title = _title_from(query)
    method = "parsed"
    if df is None:
        df, llm_title = _llm_extract(query)
        title = llm_title or title
        method = "llm-extracted"
    if df is None or df.empty:
        return {"answer": "I couldn't find a table of numbers in your message to plot. "
                          "Try a format like `soy 36, pea 23, rice 7.5` or paste a small CSV table.",
                "sector": "viz", "error": True}

    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cats = [c for c in df.columns if c not in nums]
    spec = {"chart_type": _requested_type(query) or ("line" if cats and re.search(r"year|month|date", cats[0], re.I) else "bar"),
            "x": cats[0] if cats else nums[0], "y": nums[:3] if cats else nums[1:2], "title": title,
            # parsed pairs have generic column names; label axes from the request instead
            "xlabel": "" if cats and cats[0] == "label" else None,
            "ylabel": title if len(nums) == 1 and nums[0].startswith("value") else None}
    try:
        plot = render_chart(df, spec, question=title)
    except ChartSpecError as e:
        return {"answer": f"I parsed your data but could not chart it: {e}", "sector": "viz", "error": True,
                "table_preview": df.to_dict(orient="records")}

    summary = f"Plotted {len(df)} values from your message ({method})."
    if cats and nums:
        col = nums[0]
        top, low = df.loc[df[col].idxmax()], df.loc[df[col].idxmin()]
        summary += (f" Highest {col}: {top[cats[0]]} ({top[col]:g}); lowest: {low[cats[0]]} ({low[col]:g});"
                    f" mean {df[col].mean():.3g}.")
    return {
        "answer": summary,
        "sector": "viz",
        "plot": plot,
        "columns": [str(c) for c in df.columns],
        "table_preview": df.to_dict(orient="records"),
        "contexts": [df.to_string(index=False)],
    }
