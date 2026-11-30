from pathlib import Path

import pytest

from ingestion.document_ingest import load_jats
from llm.structured import JSONExtractionError, extract_json
from utils.text import strip_reference_markers
from vectorstore.hybrid_retriever import aggregate_papers, fuse_rrf


def test_rrf_prefers_items_ranked_high_in_both():
    assert fuse_rrf([["a", "b", "c"], ["b", "a", "d"]])[:2] in (["a", "b"], ["b", "a"])
    assert fuse_rrf([["a", "b"], ["c", "b"]])[0] == "b"


def test_papers_aggregated_by_best_chunk():
    ranked = [("c1", 5.0, {"paper_id": "p1", "title": "A", "section": "Results"}),
              ("c2", 3.0, {"paper_id": "p2", "title": "B", "section": "Intro"}),
              ("c3", 4.0, {"paper_id": "p1", "title": "A", "section": "Discussion"})]
    papers = aggregate_papers(ranked, max_papers=5)
    assert [p["paper_id"] for p in papers] == ["p1", "p2"]
    assert papers[0]["matched_chunks"] == 2 and papers[0]["matched_sections"] == ["Results", "Discussion"]


@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! Here it is: {"a": 1} hope it helps'])
def test_extract_json(text):
    assert extract_json(text) == {"a": 1}


def test_extract_json_failure():
    with pytest.raises(JSONExtractionError):
        extract_json("no json here")


def test_reference_markers_stripped():
    assert strip_reference_markers("rose [12], fell [3,4] and [5–8] (see [a])") == "rose, fell and (see [a])"


JATS = """<article><front><journal-meta><journal-title-group><journal-title>Foods</journal-title></journal-title-group></journal-meta>
<article-meta><article-id pub-id-type="doi">10.1/x</article-id><article-id pub-id-type="pmcid">PMC1</article-id>
<title-group><article-title>Pea protein gels</article-title></title-group>
<contrib-group><contrib contrib-type="author"><name><surname>Smith</surname><given-names>Ann</given-names></name></contrib></contrib-group>
<pub-date><year>2024</year></pub-date><abstract><p>Pea gels were studied.</p></abstract></article-meta></front>
<body><sec><title>1. Results</title><p>Gel strength rose <xref ref-type="bibr">[4]</xref> with heating.</p>
<table-wrap><label>Table 1</label><caption><p>Gel data</p></caption><table><tr><td>pH 7</td><td>12 kPa</td></tr></table></table-wrap></sec>
<sec><title>Funding</title><p>Grant 1.</p></sec></body></article>"""


def test_jats_parser(tmp_path: Path):
    f = tmp_path / "PMC1.xml"
    f.write_text(JATS)
    loaded = load_jats(f)
    assert loaded.paper.title == "Pea protein gels" and loaded.paper.year == 2024 and loaded.paper.doi == "10.1/x"
    sections = {d.metadata["section"]: d.page_content for d in loaded.sections}
    assert set(sections) == {"Abstract", "1. Results"}  # Funding is skipped
    assert "[4]" not in sections["1. Results"] and "12 kPa" in sections["1. Results"]
