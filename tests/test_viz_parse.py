import pytest

from agents.viz_agent import looks_like_inline_data, parse_inline_data, run_viz_agent


@pytest.mark.parametrize("text,n", [
    ("Plot protein content: soy 36.5, lentil 24.6, pea 23.1, rice 7.5", 4),
    ("bar chart of fat g/100g: soy 19.9; peanut 49.2; lentil 1.1", 3),
    ("plot this\n| food | protein |\n|---|---|\n| soy | 36 |\n| pea | 23 |", 2),
    ("plot\nfood,protein,fat\nsoy,36,20\npea,23,1\nrice,7,1", 3),
])
def test_parses_common_formats(text, n):
    df = parse_inline_data(text)
    assert df is not None and len(df) == n


def test_detection_requires_plot_intent():
    assert looks_like_inline_data("Plot: soy 36, pea 23, rice 7")
    assert not looks_like_inline_data("Soy has 36 g and pea 23 g of protein per 100 g, why?")


def test_viz_agent_summary_is_computed_not_generated(tmp_root):
    out = run_viz_agent("Plot protein g per 100 g: soybean 36.5, lentil 24.6, rice 7.5")
    assert out["plot"] and "soybean (36.5)" in out["answer"] and "rice (7.5)" in out["answer"]
