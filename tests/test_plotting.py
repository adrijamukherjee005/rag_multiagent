from pathlib import Path

import pandas as pd
import pytest

from utils.plotting import ChartSpecError, coerce_spec, render_chart

DF = pd.DataFrame({"category": ["plant", "animal"], "avg_score": [0.94, 1.32]})


def test_valid_spec_is_kept():
    spec = coerce_spec(DF, {"chart_type": "bar", "x": "category", "y": ["avg_score"], "title": "AAS"})
    assert spec["chart_type"] == "bar" and spec["x"] == "category" and spec["y"] == ["avg_score"]


def test_invalid_columns_and_types_are_repaired():
    spec = coerce_spec(DF, {"chart_type": "donut", "x": "nope", "y": "Avg Score"})
    assert spec["chart_type"] in ("bar", "line") and spec["x"] == "category" and spec["y"] == ["avg_score"]


def test_render_writes_png(tmp_root):
    out = render_chart(DF, {"chart_type": "bar", "x": "category", "y": ["avg_score"]}, "test chart")
    assert Path(out["file_path"]).exists() and out["data_uri"].startswith("data:image/png;base64,")


def test_spec_cannot_execute_code():
    # A spec is data; strings that look like code are just treated as (missing) column names.
    spec = coerce_spec(DF, {"chart_type": "bar", "x": "__import__('os').system('echo hi')", "y": ["avg_score"]})
    assert spec["x"] == "category"


def test_no_numeric_column_raises():
    with pytest.raises(ChartSpecError):
        render_chart(pd.DataFrame({"a": ["x", "y"]}), None)
