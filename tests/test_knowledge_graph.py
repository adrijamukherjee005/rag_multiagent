import pytest

from knowledge_graph import ontology
from knowledge_graph.builder import build_graph, relation_for, save_graph
from knowledge_graph.query import explore, focus_types, load_graph, match_entities, shared_neighbors, to_dot

META = {"paper_id": "p1", "title": "Pea protein study", "source": "p1.xml", "year": 2024}
META2 = {"paper_id": "p2", "title": "Soy protein review", "source": "p2.xml", "year": 2023}
CHUNKS = [
    ("Pea protein study\n[Results]\nUltrasound treatment increased the solubility of pea protein isolate. "
     "Extrusion of pea protein produced a fibrous meat analogue texture.", META),
    ("Soy protein review\n[Intro]\nHigh-intensity ultrasound improved the solubility of soy protein. "
     "Enzymatic hydrolysis reduced the gel strength of soy protein.", META2),
]


def test_ontology_matches_synonyms():
    found = ontology.find_entities("Sonication and high hydrostatic pressure changed β-conglycinin and faba beans")
    assert {"ultrasound", "high pressure processing", "beta-conglycinin", "faba bean"} <= set(found)


def test_relation_typing():
    assert relation_for(ontology.PROCESS, ontology.PROPERTY) == "modifies"
    assert relation_for(ontology.SOURCE, ontology.APPLICATION) == "used_in"


@pytest.fixture(scope="module")
def graph():
    g = build_graph(CHUNKS)
    save_graph(g)
    return load_graph()


def test_graph_structure_and_polarity(graph):
    assert graph.has_node("paper:p1") and graph.has_edge("ultrasound", "solubility")
    e = graph.edges["ultrasound", "solubility"]
    assert e["relation"] == "modifies" and e["positive"] == 2 and sorted(e["papers"]) == ["p1", "p2"]
    assert graph.edges["enzymatic hydrolysis", "gelation"]["negative"] == 1


def test_multi_hop_findings(graph):
    q = "Which processing methods improve the solubility of soy protein?"
    assert focus_types(q) == [ontology.PROCESS]
    found = shared_neighbors(match_entities(q, graph), types=[ontology.PROCESS], g=graph)
    assert found and found[0]["entity"] == "ultrasound"
    facts = explore(match_entities(q, graph), graph, question=q)
    assert facts["findings"] and facts["papers"] and to_dot(facts).startswith("graph KG {")


def test_plant_based_products_are_not_animal_sources():
    found = ontology.find_entities("Pea-based meat analogues and oat milk versus beef and cow milk")
    assert found.get("meat") == 1 and found.get("milk") == 1 and "meat analogue" in found


def test_relations_read_in_type_order(graph):
    from knowledge_graph.query import _edge_view

    e = _edge_view(graph, "solubility", "ultrasound")
    assert (e["source"], e["relation"], e["target"]) == ("ultrasound", "modifies", "solubility")
