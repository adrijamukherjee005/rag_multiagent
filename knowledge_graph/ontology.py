"""
Food-protein domain ontology used to extract knowledge-graph entities from papers.

Each entry maps a canonical entity name to its type, optional attributes and a list
of surface forms (regex fragments, matched case-insensitively on word boundaries).
A curated lexicon is deterministic, fast on CPU, auditable by researchers, and does
not depend on the LLM, so the graph is identical no matter which model is configured.
Extend it by adding entries below; re-run ingestion to rebuild the graph.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

# Entity types
SOURCE = "protein_source"
PROTEIN = "protein"
PROPERTY = "functional_property"
PROCESS = "processing_method"
APPLICATION = "application"
METHOD = "analytical_method"
THEME = "theme"

ENTITY_TYPES = (SOURCE, PROTEIN, PROPERTY, PROCESS, APPLICATION, METHOD, THEME)


@dataclass(frozen=True)
class Entity:
    name: str
    type: str
    patterns: tuple[str, ...]
    attrs: dict = field(default_factory=dict, hash=False, compare=False)


def _e(name: str, etype: str, *patterns: str, **attrs) -> Entity:
    return Entity(name=name, type=etype, patterns=patterns or (re.escape(name),), attrs=attrs)


_PLANT = {"origin": "plant"}
_ANIMAL = {"origin": "animal"}
_ALT = {"origin": "alternative"}

ONTOLOGY: list[Entity] = [
    # ---- protein sources ------------------------------------------------------------
    _e("soy", SOURCE, r"soy(a)?(bean)?s?", r"glycine max", **_PLANT),
    _e("pea", SOURCE, r"peas?", r"pisum sativum", r"yellow peas?", **_PLANT),
    _e("chickpea", SOURCE, r"chick ?peas?", r"cicer arietinum", r"garbanzo", **_PLANT),
    _e("lentil", SOURCE, r"lentils?", r"lens culinaris", **_PLANT),
    _e("faba bean", SOURCE, r"fa(b|v)a beans?", r"broad beans?", r"vicia faba", **_PLANT),
    _e("mung bean", SOURCE, r"mung ?beans?", r"vigna radiata", **_PLANT),
    _e("lupin", SOURCE, r"lupin(e|s)?", r"lupinus", **_PLANT),
    _e("common bean", SOURCE, r"common beans?", r"kidney beans?", r"black beans?", r"phaseolus vulgaris", **_PLANT),
    _e("peanut", SOURCE, r"peanuts?", r"groundnuts?", **_PLANT),
    _e("canola", SOURCE, r"canola", r"rapeseeds?", r"brassica napus", **_PLANT),
    _e("sunflower", SOURCE, r"sunflower", **_PLANT),
    _e("hemp", SOURCE, r"hemp( ?seed)?", r"cannabis sativa", **_PLANT),
    _e("potato", SOURCE, r"potato(es)?", **_PLANT),
    _e("rice", SOURCE, r"rice", r"oryza sativa", **_PLANT),
    _e("wheat", SOURCE, r"wheat", r"triticum", **_PLANT),
    _e("oat", SOURCE, r"oats?", r"avena sativa", **_PLANT),
    _e("maize", SOURCE, r"maize", r"corn", **_PLANT),
    _e("quinoa", SOURCE, r"quinoa", **_PLANT),
    _e("almond", SOURCE, r"almonds?", **_PLANT),
    _e("flaxseed", SOURCE, r"flax ?seeds?", r"linseeds?", **_PLANT),
    _e("microalgae", SOURCE, r"micro-?algae", r"spirulina", r"chlorella", r"arthrospira", **_ALT),
    _e("duckweed", SOURCE, r"duckweed", r"lemna", r"water lentils?", **_ALT),
    _e("fungal protein", SOURCE, r"mycoproteins?", r"fungal proteins?", r"mycelium", **_ALT),
    _e("insect", SOURCE, r"insects?", r"crickets?", r"mealworms?", r"black soldier fly", **_ALT),
    # Animal sources exclude their plant-based counterparts ("meat analogue", "oat milk", ...),
    # which are matched by the application entities instead.
    _e("milk", SOURCE, r"(?<!plant-based )(?<!plant based )(?<!non-)(?<!soy )(?<!oat )(?<!almond )(?<!rice )(?<!pea )(?<!coconut )(?:milk|dairy)(?!\s+(?:analog|analogue|alternative|substitute|replac|imitat|mimic|-?like|free))", **_ANIMAL),
    _e("egg", SOURCE, r"(?<!plant-based )(?<!plant based )(?<!non-)(?<!soy )(?<!oat )(?<!almond )(?<!rice )(?<!pea )(?<!coconut )(?:eggs?|egg whites?|egg yolks?)(?!\s+(?:analog|analogue|alternative|substitute|replac|imitat|mimic|-?like|free))", **_ANIMAL),
    _e("meat", SOURCE, r"(?<!plant-based )(?<!plant based )(?<!non-)(?<!soy )(?<!oat )(?<!almond )(?<!rice )(?<!pea )(?<!coconut )(?:meat|beef|pork|chicken|poultry)(?!\s+(?:analog|analogue|alternative|substitute|replac|imitat|mimic|-?like|free))", **_ANIMAL),
    _e("fish", SOURCE, r"fish", r"salmon", r"surimi", **_ANIMAL),
    # ---- specific proteins ---------------------------------------------------------
    _e("glycinin", PROTEIN, r"glycinin", r"11 ?s globulins?"),
    _e("beta-conglycinin", PROTEIN, r"(β|beta)-?conglycinin", r"7 ?s globulins?"),
    _e("legumin", PROTEIN, r"legumins?"),
    _e("vicilin", PROTEIN, r"vicilins?", r"convicilins?"),
    _e("albumin", PROTEIN, r"albumins?"),
    _e("globulin", PROTEIN, r"globulins?"),
    _e("gluten", PROTEIN, r"gluten", r"gliadins?", r"glutenins?"),
    _e("zein", PROTEIN, r"zeins?"),
    _e("cruciferin", PROTEIN, r"cruciferins?", r"napins?"),
    _e("patatin", PROTEIN, r"patatins?"),
    _e("RuBisCO", PROTEIN, r"rubisco", r"ribulose-1,5-bisphosphate carboxylase"),
    _e("oleosin", PROTEIN, r"oleosins?", r"oil bodies", r"oleosomes?"),
    _e("leghemoglobin", PROTEIN, r"leghemoglobins?", r"leghaemoglobins?"),
    _e("casein", PROTEIN, r"caseins?", r"caseinates?", r"casein micelles?"),
    _e("whey protein", PROTEIN, r"whey( proteins?)?", r"(β|beta)-?lactoglobulin", r"(α|alpha)-?lactalbumin"),
    _e("ovalbumin", PROTEIN, r"ovalbumins?"),
    _e("myofibrillar protein", PROTEIN, r"myofibrillar proteins?", r"myosins?", r"actins?"),
    _e("collagen", PROTEIN, r"collagens?", r"gelatins?"),
    _e("bioactive peptides", PROTEIN, r"bioactive peptides?", r"antihypertensive peptides?", r"ace-?inhibitory peptides?"),
    _e("allergen", PROTEIN, r"allergens?", r"allergenic proteins?"),
    # ---- functional properties -----------------------------------------------------
    _e("solubility", PROPERTY, r"solubility", r"soluble"),
    _e("emulsifying properties", PROPERTY, r"emulsif(ying|ication|ier)", r"emulsion stability", r"emulsifying activity"),
    _e("foaming properties", PROPERTY, r"foam(ing|ability)?", r"foam stability"),
    _e("gelation", PROPERTY, r"gel(ation|ling|ling properties|s)?", r"gel strength"),
    _e("water holding capacity", PROPERTY, r"water[- ](holding|binding|absorption) capacit(y|ies)", r"\bwhc\b"),
    _e("oil holding capacity", PROPERTY, r"oil[- ](holding|binding|absorption) capacit(y|ies)", r"\bohc\b"),
    _e("viscosity", PROPERTY, r"viscosity", r"viscoelastic(ity)?"),
    _e("rheology", PROPERTY, r"rheolog(y|ical)"),
    _e("texture", PROPERTY, r"textur(e|al)", r"hardness", r"chewiness", r"fibrous structure"),
    _e("digestibility", PROPERTY, r"digestibility", r"in vitro digestion", r"diaas", r"pdcaas"),
    _e("amino acid profile", PROPERTY, r"amino acid (profile|composition|score)s?", r"essential amino acids?", r"limiting amino acids?"),
    _e("allergenicity", PROPERTY, r"allergenicity", r"immunoreactivity", r"ige binding"),
    _e("thermal stability", PROPERTY, r"thermal stability", r"denaturation temperature", r"heat stability"),
    _e("surface hydrophobicity", PROPERTY, r"surface hydrophobicity"),
    _e("aggregation", PROPERTY, r"aggregation", r"aggregates?"),
    _e("secondary structure", PROPERTY, r"secondary structures?", r"(α|alpha)-?helix", r"(β|beta)-?sheets?"),
    _e("off-flavour", PROPERTY, r"off-?flavou?rs?", r"beany( flavou?r)?", r"bitterness"),
    _e("colour", PROPERTY, r"colou?r"),
    _e("antioxidant activity", PROPERTY, r"antioxidant (activity|capacity|properties)"),
    _e("interfacial properties", PROPERTY, r"interfacial (properties|tension|adsorption)"),
    _e("binding properties", PROPERTY, r"binding properties", r"binders?"),
    # ---- processing / modification methods -----------------------------------------
    _e("extrusion", PROCESS, r"extru(sion|ded|der)", r"high[- ]moisture extrusion", r"\bhmec?\b", r"low[- ]moisture extrusion"),
    _e("high pressure processing", PROCESS, r"high[- ]pressure (processing|treatment)", r"high hydrostatic pressure", r"\bhhp\b", r"\bhpp\b"),
    _e("high pressure homogenization", PROCESS, r"high[- ]pressure homogeni[sz]ation", r"\bhph\b", r"microfluidi[sz]ation"),
    _e("ultrasound", PROCESS, r"ultrasound", r"ultrasonic(ation)?", r"sonication"),
    _e("cold plasma", PROCESS, r"cold plasma", r"atmospheric plasma"),
    _e("pulsed electric field", PROCESS, r"pulsed electric fields?", r"\bpef\b"),
    _e("microwave", PROCESS, r"microwaves?"),
    _e("heat treatment", PROCESS, r"heat treatments?", r"thermal treatments?", r"heating"),
    _e("pH shifting", PROCESS, r"ph[- ]shift(ing)?", r"alkaline treatment", r"acid treatment"),
    _e("enzymatic hydrolysis", PROCESS, r"enzymatic(ally)? hydroly(sis|sed|zed|sates?)", r"protein hydrolysates?", r"protease", r"alcalase", r"trypsin"),
    _e("fermentation", PROCESS, r"ferment(ation|ed)", r"lactic acid bacteria", r"lactobacillus"),
    _e("glycation", PROCESS, r"glycation", r"maillard( reaction)?", r"glycosylation", r"conjugat(e|es|ion)"),
    _e("transglutaminase cross-linking", PROCESS, r"transglutaminase", r"cross-?link(ing|ed)?"),
    _e("germination", PROCESS, r"germinat(ion|ed)", r"sprout(ing|ed)"),
    _e("dry fractionation", PROCESS, r"dry fractionation", r"air classification"),
    _e("protein extraction", PROCESS, r"alkaline extraction", r"isoelectric precipitation", r"protein extraction", r"wet fractionation"),
    _e("membrane filtration", PROCESS, r"ultrafiltration", r"membrane (filtration|separation)", r"diafiltration"),
    _e("spray drying", PROCESS, r"spray[- ]dr(y|ying|ied)"),
    _e("freeze drying", PROCESS, r"freeze[- ]dr(y|ying|ied)", r"lyophili[sz](ation|ed)"),
    _e("protein-polysaccharide complexation", PROCESS, r"protein-polysaccharide", r"complex coacervat(es|ion)", r"pectin", r"xanthan", r"carrageenan", r"chitosan"),
    _e("ball milling", PROCESS, r"ball[- ]mill(ing)?"),
    _e("3D printing", PROCESS, r"3d[- ]print(ing|ed)", r"additive manufacturing"),
    _e("shear cell technology", PROCESS, r"shear cells?", r"couette cell"),
    _e("precision fermentation", PROCESS, r"precision fermentation", r"recombinant proteins?"),
    # ---- applications / products ---------------------------------------------------
    _e("meat analogue", APPLICATION, r"meat (analog(ue)?s?|alternatives?|substitutes?)", r"plant-based meats?", r"textured vegetable protein", r"\btvp\b"),
    _e("dairy alternative", APPLICATION, r"dairy (alternatives?|analog(ue)?s?|substitutes?)", r"plant-based (milks?|cheeses?|yog(h)?urts?|beverages?)", r"non-dairy"),
    _e("egg substitute", APPLICATION, r"egg (substitutes?|replacers?|alternatives?)", r"plant-based eggs?"),
    _e("cultured meat", APPLICATION, r"cultured meat", r"cultivated meat", r"cell-based meat"),
    _e("emulsion", APPLICATION, r"emulsions?", r"pickering emulsions?", r"oleogels?"),
    _e("encapsulation", APPLICATION, r"encapsulat(ion|ed)", r"microcapsules?", r"nanoparticles?", r"delivery systems?"),
    _e("edible film", APPLICATION, r"edible (films?|coatings?)", r"packaging films?"),
    _e("bakery", APPLICATION, r"baker(y|ies)", r"bread", r"cakes?", r"biscuits?", r"pasta"),
    _e("infant formula", APPLICATION, r"infant formulas?"),
    _e("sports nutrition", APPLICATION, r"sports nutrition", r"muscle protein synthesis"),
    # ---- analytical / computational methods ----------------------------------------
    _e("AlphaFold", METHOD, r"alpha ?fold( ?[23])?"),
    _e("protein structure prediction", METHOD, r"(protein )?structure prediction", r"homology model(l)?ing", r"rosetta ?fold", r"esmfold"),
    _e("molecular dynamics", METHOD, r"molecular dynamics", r"\bmd simulations?"),
    _e("molecular docking", METHOD, r"molecular docking", r"docking"),
    _e("machine learning", METHOD, r"machine learning", r"deep learning", r"neural networks?", r"artificial intelligence", r"random forest"),
    _e("proteomics", METHOD, r"proteomics?", r"peptidomics?", r"mass spectrometry", r"lc-ms(/ms)?"),
    _e("FTIR", METHOD, r"ftir", r"fourier[- ]transform infrared"),
    _e("circular dichroism", METHOD, r"circular dichroism"),
    _e("SDS-PAGE", METHOD, r"sds-?page", r"electrophoresis"),
    _e("DSC", METHOD, r"differential scanning calorimetry", r"\bdsc\b"),
    _e("microscopy", METHOD, r"scanning electron microscop(y|e)", r"\bsem\b", r"confocal", r"microscop(y|ic)"),
    _e("life cycle assessment", METHOD, r"life[- ]cycle assessments?", r"\blca\b"),
    # ---- themes --------------------------------------------------------------------
    _e("sustainability", THEME, r"sustainab(le|ility)"),
    _e("greenhouse gas emissions", THEME, r"greenhouse gas(es)?( emissions)?", r"\bghg\b", r"carbon footprint", r"co2[- ]eq"),
    _e("land use", THEME, r"land use"),
    _e("water footprint", THEME, r"water (use|footprint)"),
    _e("food security", THEME, r"food security"),
    _e("human health", THEME, r"human health", r"cardiovascular", r"chronic disease", r"type 2 diabetes"),
    _e("consumer acceptance", THEME, r"consumer (acceptance|perception|preference)s?", r"sensory (evaluation|analysis|properties)"),
    _e("antinutritional factors", THEME, r"anti-?nutritional factors?", r"phytic acid", r"phytates?", r"trypsin inhibitors?", r"tannins?", r"lectins?"),
]


@lru_cache(maxsize=1)
def compiled() -> list[tuple[Entity, re.Pattern]]:
    out = []
    for ent in ONTOLOGY:
        alternation = "|".join(f"(?:{p})" for p in ent.patterns)
        out.append((ent, re.compile(rf"(?<![\w-])(?:{alternation})(?![\w-])", re.IGNORECASE)))
    return out


@lru_cache(maxsize=1)
def by_name() -> dict[str, Entity]:
    return {e.name: e for e in ONTOLOGY}


def find_entities(text: str) -> dict[str, int]:
    """Return {canonical entity name: mention count} for all ontology entities in text."""
    found: dict[str, int] = {}
    for ent, pattern in compiled():
        n = len(pattern.findall(text))
        if n:
            found[ent.name] = n
    return found
