"""
Declarative chart rendering.

The LLM never writes executable code. It proposes a small JSON *chart spec*
({"chart_type", "x", "y", "hue", "title", ...}); `coerce_spec()` validates it against
the actual DataFrame (unknown columns are repaired with heuristics) and
`render_chart()` draws it with fixed, accessible styling. This removes the arbitrary
code execution risk of `exec()`-ing model output (which allowed e.g. `df.to_csv(...)`
to write files or `pd.read_csv(...)` to read them) and makes charts consistent.
"""
from __future__ import annotations

import base64
import io
import logging
import re
import uuid
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless backend, no display required
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from config.settings import settings  # noqa: E402

logger = logging.getLogger(__name__)

CHART_TYPES = ("bar", "barh", "grouped_bar", "stacked_bar", "line", "scatter", "box", "hist", "pie")

# Categorical slots in fixed order (validated colourblind-safe on adjacent pairs).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
MAX_CATEGORIES = 30


class ChartSpecError(ValueError):
    pass


def _numeric_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def _categorical_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in _numeric_cols(df)]


def _match_col(df: pd.DataFrame, name: Any) -> str | None:
    if not isinstance(name, str) or not name:
        return None
    if name in df.columns:
        return name
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())  # noqa: E731
    for c in df.columns:
        if norm(c) == norm(name):
            return c
    return None


def default_spec(df: pd.DataFrame, question: str = "") -> dict:
    """Heuristic chart for a result set when the model's spec is missing or invalid."""
    nums, cats = _numeric_cols(df), _categorical_cols(df)
    q = question.lower()
    if not nums:
        raise ChartSpecError("no numeric column to plot")
    if cats:
        x = cats[0]
        time_like = re.search(r"year|date|month|time|day", x, re.I)
        if len(cats) >= 2 and df[cats[1]].nunique() <= 8:
            return {"chart_type": "line" if time_like else "grouped_bar", "x": x, "y": [nums[0]], "hue": cats[1]}
        return {"chart_type": "line" if (time_like or "trend" in q) else "bar", "x": x, "y": nums[:3]}
    if len(nums) >= 2:
        return {"chart_type": "scatter", "x": nums[0], "y": [nums[1]]}
    return {"chart_type": "hist", "x": nums[0], "y": []}


def coerce_spec(df: pd.DataFrame, raw: dict | None, question: str = "") -> dict:
    """Validate a model-proposed spec against `df`, repairing it where possible."""
    raw = raw or {}
    spec: dict[str, Any] = {}
    ctype = str(raw.get("chart_type", "")).lower().strip().replace(" ", "_")
    ctype = {"column": "bar", "horizontal_bar": "barh", "histogram": "hist", "boxplot": "box",
             "area": "line", "stacked": "stacked_bar", "grouped": "grouped_bar"}.get(ctype, ctype)

    x = _match_col(df, raw.get("x"))
    ys_raw = raw.get("y") or []
    ys_raw = [ys_raw] if isinstance(ys_raw, str) else list(ys_raw)
    ys = [c for c in (_match_col(df, y) for y in ys_raw) if c and c in _numeric_cols(df)]
    hue = _match_col(df, raw.get("hue"))

    if ctype not in CHART_TYPES or x is None or (ctype not in ("hist",) and not ys):
        fallback = default_spec(df, question)
        # keep whatever valid parts the model got right
        ctype = ctype if ctype in CHART_TYPES else fallback["chart_type"]
        x = x or fallback["x"]
        ys = ys or [y for y in fallback["y"] if y != x] or [c for c in _numeric_cols(df) if c != x][:1]
        hue = hue or fallback.get("hue")
    if ctype in ("grouped_bar", "stacked_bar") and not hue and len(ys) < 2:
        ctype = "bar"
    if hue in (x, *ys) or (hue and df[hue].nunique() > 8):
        hue = None
    if ctype == "pie" and (len(ys) != 1 or (df[ys[0]] < 0).any()):
        ctype = "bar"

    spec.update({
        "chart_type": ctype, "x": x, "y": ys, "hue": hue,
        "title": str(raw.get("title") or question or "Chart")[:90],
        "xlabel": str(raw["xlabel"]) if raw.get("xlabel") is not None else (x or "").replace("_", " "),
        "ylabel": str(raw.get("ylabel") or (", ".join(ys).replace("_", " ") if len(ys) == 1 else "value")),
        "sort": raw.get("sort") if raw.get("sort") in ("asc", "desc") else None,
    })
    return spec


def _style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)


def _label_bars(ax, bars, horizontal: bool = False) -> None:
    if len(bars) > 16:
        return  # too many to label cleanly; the table view carries the values
    for b in bars:
        val = b.get_width() if horizontal else b.get_height()
        txt = f"{val:,.2f}".rstrip("0").rstrip(".") if abs(val) < 100 else f"{val:,.0f}"
        if horizontal:
            ax.annotate(txt, (val, b.get_y() + b.get_height() / 2), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TEXT_2)
        else:
            ax.annotate(txt, (b.get_x() + b.get_width() / 2, val), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=TEXT_2)


def _draw(ax, df: pd.DataFrame, spec: dict) -> None:
    ctype, x, ys, hue = spec["chart_type"], spec["x"], spec["y"], spec["hue"]
    data = df.copy()
    if spec.get("sort") and ys:
        data = data.sort_values(ys[0], ascending=spec["sort"] == "asc")

    if ctype in ("bar", "barh") and not hue:
        data = data.head(MAX_CATEGORIES)
        labels = data[x].astype(str)
        n_series = len(ys)
        # thin marks: few categories get proportionally narrower bars, never a wall of colour
        width = min(0.8 / n_series, 0.45, 0.12 * max(len(data), 1))
        positions = range(len(data))
        for i, y in enumerate(ys):
            offs = [p + (i - (n_series - 1) / 2) * width for p in positions]
            if ctype == "barh":
                bars = ax.barh(offs, data[y], height=width * 0.9, color=PALETTE[i % 8], label=y.replace("_", " "))
            else:
                bars = ax.bar(offs, data[y], width=width * 0.9, color=PALETTE[i % 8], label=y.replace("_", " "))
            if n_series == 1:
                _label_bars(ax, bars, horizontal=ctype == "barh")
        if ctype == "barh":
            ax.set_yticks(list(positions), labels)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", color=GRID, linewidth=1)
        else:
            ax.set_xticks(list(positions), labels, rotation=35 if len(data) > 5 else 0,
                          ha="right" if len(data) > 5 else "center")
    elif ctype in ("grouped_bar", "stacked_bar", "bar", "barh"):
        y = ys[0]
        if hue:
            pivot = data.pivot_table(index=x, columns=hue, values=y, aggfunc="mean")
        else:
            pivot = data.set_index(x)[ys]
        pivot = pivot.iloc[:MAX_CATEGORIES, :8]
        pivot.plot(kind="bar", stacked=ctype == "stacked_bar", ax=ax, width=0.75,
                   color=PALETTE[: pivot.shape[1]], edgecolor="white", linewidth=1)
        ax.tick_params(axis="x", rotation=35 if len(pivot) > 5 else 0)
        if len(pivot) > 5:
            plt.setp(ax.get_xticklabels(), ha="right")
    elif ctype == "line":
        if hue:
            for i, (key, grp) in enumerate(list(data.groupby(hue))[:8]):
                ax.plot(grp[x], grp[ys[0]], color=PALETTE[i], linewidth=2, marker="o", markersize=4, label=str(key))
        else:
            for i, y in enumerate(ys[:8]):
                ax.plot(data[x].astype(str) if not pd.api.types.is_numeric_dtype(data[x]) else data[x],
                        data[y], color=PALETTE[i], linewidth=2, marker="o", markersize=4, label=y.replace("_", " "))
    elif ctype == "scatter":
        if hue:
            for i, (key, grp) in enumerate(list(data.groupby(hue))[:3]):
                ax.scatter(grp[x], grp[ys[0]], color=PALETTE[i], s=40, edgecolors="white", linewidths=1, label=str(key))
        else:
            ax.scatter(data[x], data[ys[0]], color=PALETTE[0], s=40, edgecolors="white", linewidths=1)
        if len(data) <= 25 and _categorical_cols(data):
            label_col = _categorical_cols(data)[0]
            for _, r in data.iterrows():
                ax.annotate(str(r[label_col]), (r[x], r[ys[0]]), xytext=(4, 3), textcoords="offset points",
                            fontsize=7, color=TEXT_2)
    elif ctype == "box":
        if hue or (x in _categorical_cols(data)):
            group = hue or x
            groups = list(data.groupby(group))[:8]
            ax.boxplot([g[ys[0]].dropna() for _, g in groups], tick_labels=[str(k) for k, _ in groups],
                       patch_artist=True, boxprops={"facecolor": PALETTE[0] + "55", "color": PALETTE[0]},
                       medianprops={"color": TEXT})
        else:
            ax.boxplot([data[y].dropna() for y in ys], tick_labels=ys)
    elif ctype == "hist":
        col = x if x in _numeric_cols(data) else ys[0]
        ax.hist(data[col].dropna(), bins=min(30, max(5, len(data) // 4)), color=PALETTE[0], edgecolor="white")
        spec["xlabel"], spec["ylabel"] = col.replace("_", " "), "count"
    elif ctype == "pie":
        vals = data.head(8)
        ax.pie(vals[ys[0]], labels=vals[x].astype(str), colors=PALETTE[: len(vals)],
               wedgeprops={"edgecolor": "white", "linewidth": 2}, textprops={"color": TEXT, "fontsize": 9},
               autopct="%1.0f%%")
        ax.axis("equal")
        return
    else:
        raise ChartSpecError(f"unsupported chart type {ctype}")

    _style_axes(ax)
    ax.set_xlabel(spec["xlabel"], color=TEXT_2, fontsize=10)
    ax.set_ylabel(spec["ylabel"], color=TEXT_2, fontsize=10)
    handles, _ = ax.get_legend_handles_labels()
    if len(handles) >= 2:
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    elif ax.get_legend():
        ax.get_legend().remove()


def render_chart(df: pd.DataFrame, raw_spec: dict | None, question: str = "") -> dict[str, Any]:
    """Render a validated chart; returns file path, base64 PNG, data URI and the final spec."""
    if df.empty:
        raise ChartSpecError("no rows to plot")
    spec = coerce_spec(df, raw_spec, question)

    plt.close("all")
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    try:
        _draw(ax, df, spec)
        ax.set_title(spec["title"], color=TEXT, fontsize=12, loc="left", pad=12)
        fig.tight_layout()

        output_dir = Path(settings.plots_output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9]+", "_", spec["title"])[:40].strip("_") or "chart"
        filepath = output_dir / f"{stem}_{uuid.uuid4().hex[:8]}.png"
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    except Exception as e:  # noqa: BLE001
        raise ChartSpecError(f"could not render chart: {e}") from e
    finally:
        plt.close(fig)

    png = buf.getvalue()
    filepath.write_bytes(png)
    b64 = base64.b64encode(png).decode("utf-8")
    logger.info("Saved chart to %s", filepath)
    return {"file_path": str(filepath), "base64_png": b64, "data_uri": f"data:image/png;base64,{b64}", "spec": spec}
