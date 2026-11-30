"""
Builds the research-paper corpus from Europe PMC's open-access full-text collection.

Europe PMC is free, needs no API key, and serves full text as JATS XML, which keeps
the paper's real metadata (title, authors, journal, year, DOI) and section structure.
Downloaded files land in DOCUMENTS_DIR as `<PMCID>.xml` and are picked up by
`python -m ingestion.document_ingest` like any PDF/DOCX a researcher drops there.

Usage:
    python -m data_sources.europe_pmc                       # default food-protein topics
    python -m data_sources.europe_pmc --per-topic 10
    python -m data_sources.europe_pmc --query '"faba bean" AND protein AND gelation' --max 5
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from config.settings import settings

logging.basicConfig(level=settings.log_level)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return isinstance(exc, (httpx.TransportError, httpx.TimeoutException))


_retry = retry(
    retry=retry_if_exception(_is_transient),
    wait=wait_exponential(multiplier=1, min=2, max=15),
    stop=stop_after_attempt(4),
    reraise=True,
)


@_retry
def _get(client: httpx.Client, url: str, params: dict | None = None, allow_404: bool = False) -> httpx.Response:
    resp = client.get(url, params=params)
    if allow_404 and resp.status_code == 404:
        return resp
    resp.raise_for_status()
    return resp

SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
# NCBI PMC E-utilities: same open-access corpus, used as a fallback when Europe PMC is down.
NCBI_SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

# Research themes for the plant-protein / food-functionality project.
DEFAULT_TOPICS: dict[str, str] = {
    "plant_protein_functionality": (
        '("plant protein" OR "pulse protein" OR "legume protein" OR "pea protein" OR "soy protein") '
        'AND ("functional properties" OR functionality OR emulsifying OR gelation OR solubility)'
    ),
    "animal_to_plant_replacement": (
        '("meat analogue" OR "meat analog" OR "meat alternative" OR "dairy alternative" '
        'OR "plant-based milk" OR "plant-based cheese") AND protein'
    ),
    "sustainability": (
        '("plant protein" OR "alternative protein" OR "plant-based diet") '
        'AND (sustainability OR sustainable OR "greenhouse gas" OR "life cycle assessment") '
        'AND ("animal protein" OR meat OR dairy)'
    ),
    "alphafold_food_proteins": (
        '(AlphaFold OR "protein structure prediction") '
        'AND (food OR "plant protein" OR "food protein" OR allergen OR peptide)'
    ),
    "food_protein_dynamics": (
        '("molecular dynamics" OR "molecular docking") '
        'AND ("food protein" OR "plant protein" OR "soy protein" OR "pea protein" '
        'OR "whey protein" OR glycinin OR legumin)'
    ),
    "plant_vs_animal_nutrition": (
        '("plant protein" AND "animal protein") '
        'AND (digestibility OR "amino acid" OR DIAAS OR PDCAAS OR "protein quality")'
    ),
}

BASE_FILTER = "OPEN_ACCESS:y AND IN_EPMC:y AND PUB_YEAR:[2018 TO 2026] AND LANG:eng"


def search_europepmc(query: str, max_results: int, client: httpx.Client) -> list[dict]:
    params = {
        "query": f"({query}) AND {BASE_FILTER}",
        "format": "json",
        "resultType": "lite",
        "pageSize": min(max_results * 3, 100),  # over-fetch: some lack full-text XML
        "sort": "RELEVANCE",
    }
    resp = _get(client, SEARCH_URL, params=params)
    hits = resp.json().get("resultList", {}).get("result", [])
    return [{"pmcid": h["pmcid"], "title": h.get("title", "")} for h in hits if h.get("pmcid")]


def search_ncbi(query: str, max_results: int, client: httpx.Client) -> list[dict]:
    params = {
        "db": "pmc",
        "term": f"({query}) AND open access[filter] AND 2018:2026[pdat] AND english[lang]",
        "retmax": min(max_results * 3, 100),
        "retmode": "json",
        "sort": "relevance",
    }
    resp = _get(client, NCBI_SEARCH_URL, params=params)
    ids = resp.json().get("esearchresult", {}).get("idlist", [])
    return [{"pmcid": f"PMC{i}", "title": ""} for i in ids]


def search(query: str, max_results: int, client: httpx.Client) -> list[dict]:
    """Return open-access hits as [{"pmcid", "title"}]; Europe PMC first, NCBI PMC as fallback."""
    try:
        return search_europepmc(query, max_results, client)
    except httpx.HTTPError as e:
        logger.warning("Europe PMC search unavailable (%s); falling back to NCBI PMC.", e)
        return search_ncbi(query, max_results, client)


def download_fulltext(pmcid: str, dest_dir: Path, client: httpx.Client) -> Path | None:
    dest = dest_dir / f"{pmcid}.xml"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    text = None
    try:
        resp = _get(client, FULLTEXT_URL.format(pmcid=pmcid), allow_404=True)
        if resp.status_code == 200 and "<body" in resp.text:
            text = resp.text
    except httpx.HTTPError as e:
        logger.info("Europe PMC full text failed for %s (%s); trying NCBI.", pmcid, e)
    if text is None:
        resp = _get(client, NCBI_FETCH_URL, params={"db": "pmc", "id": pmcid.removeprefix("PMC"), "rettype": "xml"})
        if "<body" in resp.text:
            text = resp.text
    if text is None:
        logger.info("No usable full text for %s", pmcid)
        return None
    dest.write_text(text, encoding="utf-8")
    return dest


def fetch_topics(
    topics: dict[str, str], per_topic: int, dest_dir: str | None = None
) -> list[Path]:
    out_dir = Path(dest_dir or settings.documents_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    seen: set[str] = set()

    with httpx.Client(timeout=60, headers={"User-Agent": "food-protein-research-assistant/1.0"}) as client:
        for name, query in topics.items():
            hits = search(query, per_topic, client)
            got = 0
            for hit in hits:
                if got >= per_topic:
                    break
                pmcid = hit["pmcid"]
                if pmcid in seen:
                    continue
                seen.add(pmcid)
                path = download_fulltext(pmcid, out_dir, client)
                time.sleep(0.2)  # be polite to the public API
                if path:
                    saved.append(path)
                    got += 1
                    logger.info("[%s] %s  %s", name, pmcid, hit.get("title", "")[:90])
            logger.info("Topic '%s': %d papers", name, got)

    logger.info("Downloaded %d papers into %s", len(saved), out_dir)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch open-access papers from Europe PMC")
    parser.add_argument("--per-topic", type=int, default=7, help="Papers per default topic")
    parser.add_argument("--query", default=None, help="Custom Europe PMC query instead of default topics")
    parser.add_argument("--max", type=int, default=10, help="Max papers for --query")
    parser.add_argument("--dest", default=None, help="Destination directory (default DOCUMENTS_DIR)")
    args = parser.parse_args()

    if args.query:
        fetch_topics({"custom": args.query}, args.max, args.dest)
    else:
        fetch_topics(DEFAULT_TOPICS, args.per_topic, args.dest)


if __name__ == "__main__":
    main()
