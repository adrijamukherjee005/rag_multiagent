import pytest

from agents.planner_agent import _table_signal
from agents.synthesizer import _is_followup, _keeps_citations

SCHEMA = """TABLE protein_sources__foods (37 rows)
  - food (TEXT)
  - category (TEXT) values: 'plant', 'animal'
  - amino_acid_score (FLOAT)
  - limiting_amino_acid (TEXT) values: 'lysine', 'leucine'"""


@pytest.mark.parametrize("q,strong", [
    ("Which foods have lysine as the limiting amino acid?", True),
    ("What is the amino acid score of quinoa?", True),
    ("How does ultrasound change pea protein solubility?", False),
])
def test_table_signal(q, strong):
    assert _table_signal(q, SCHEMA)[0] is strong


@pytest.mark.parametrize("q,expected", [
    ("What about its digestibility?", True),
    ("and pea?", True),
    ("Compare the average amino acid score of plant and animal foods as a bar chart", False),
    ("Which foods have lysine that is limiting?", False),
])
def test_followup_detection(q, expected):
    assert _is_followup(q) is expected


def test_synthesis_must_keep_citations():
    src = "A [1]. B [2]. C [E1]."
    assert _keeps_citations(src, "A and B [1][2], C [E1].")
    assert not _keeps_citations(src, "A and B.")
    assert not _keeps_citations(src, "A [1][2][E1] and D [9].")
