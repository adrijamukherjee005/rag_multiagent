"""
Ingests research papers and documents into ChromaDB, then rebuilds the knowledge graph.

Supported: PDF, JATS XML (Europe PMC / PubMed Central full text), DOCX, PPTX, TXT, MD.

Every chunk carries paper-level metadata (paper_id, title, authors, year, journal, doi,
url, section) so answers can cite and list the matching *papers*, not just chunks.

Re-running ingestion is idempotent: chunk ids are deterministic, a file whose content
hash is unchanged is skipped, and a changed file has its old chunks replaced.

Usage:
    python -m ingestion.document_ingest --path data/documents
    python -m ingestion.document_ingest --path data/documents --file report.pdf
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings
from ingestion.versioning import bump_data_version
from utils.text import strip_reference_markers

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".pptx", ".docx", ".xml", ".txt", ".md"}

# Back-matter sections that add noise to retrieval.
_SKIP_SECTIONS = re.compile(
    r"^\s*(\d+\.?\s*)?(author(s')? contributions?|funding|conflicts? of interest|competing interests?"
    r"|acknowledg(e)?ments?|data availability|declaration|ethics|abbreviations|supplementary"
    r"|credit authorship|institutional review|informed consent|references)\b",
    re.IGNORECASE,
)
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.IGNORECASE)


@dataclass
class PaperMeta:
    paper_id: str
    title: str
    authors: str = ""
    year: int | None = None
    journal: str = ""
    doi: str = ""
    url: str = ""

    def as_metadata(self) -> dict:
        meta = {
            "paper_id": self.paper_id,
            "title": self.title,
            "authors": self.authors,
            "journal": self.journal,
            "doi": self.doi,
            "url": self.url,
        }
        if self.year:
            meta["year"] = int(self.year)
        return meta


@dataclass
class LoadedFile:
    paper: PaperMeta
    sections: list[Document] = field(default_factory=list)


def _format_authors(names: list[str]) -> str:
    if not names:
        return ""
    return ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# --------------------------------------------------------------------------- JATS XML
def _jats_text(el: ET.Element | None) -> str:
    """Element text with the paper's numeric bibliography markers ("[12]") removed, so they are
    never mistaken for the assistant's own [n] citations. Author-year citations are kept."""
    return strip_reference_markers(_clean_ws("".join(el.itertext()))) if el is not None else ""


def _jats_section_blocks(sec: ET.Element) -> list[str]:
    """Paragraphs, table contents and figure captions of a section (not its subsections)."""
    blocks: list[str] = []
    for child in sec:
        tag = child.tag.split("}")[-1]
        if tag == "p":
            blocks.append(_jats_text(child))
        elif tag in ("table-wrap", "fig"):
            label = _jats_text(child.find("label"))
            caption = _jats_text(child.find("caption"))
            rows = []
            for tr in child.iter("tr"):
                cells = [strip_reference_markers(_clean_ws("".join(c.itertext()))) for c in tr if c.tag in ("td", "th")]
                if any(cells):
                    rows.append(" | ".join(cells))
            blocks.append("\n".join(x for x in [f"{label} {caption}".strip(), *rows] if x))
        elif tag in ("list", "disp-quote", "boxed-text"):
            blocks.append(_jats_text(child))
    return [b for b in blocks if b]


def load_jats(path: Path) -> LoadedFile:
    root = ET.parse(path).getroot()
    if root.tag == "pmc-articleset":  # NCBI efetch wraps the article
        root = root.find("article")
        if root is None:
            raise ValueError("empty pmc-articleset")
    meta = root.find("front/article-meta")
    if meta is None:
        raise ValueError("not a JATS article (no front/article-meta)")

    ids = {e.get("pub-id-type"): (e.text or "").strip() for e in meta.findall("article-id")}
    doi = ids.get("doi", "")
    pmcid = ids.get("pmcid") or ids.get("pmc") or path.stem
    if pmcid and not pmcid.upper().startswith("PMC") and pmcid.isdigit():
        pmcid = f"PMC{pmcid}"

    names = []
    for contrib in meta.findall("contrib-group/contrib"):
        if contrib.get("contrib-type") not in (None, "author"):
            continue
        surname = contrib.findtext("name/surname") or contrib.findtext("string-name/surname")
        given = contrib.findtext("name/given-names") or ""
        if surname:
            names.append(f"{surname} {given[:1]}".strip())

    year = None
    for pd_el in meta.findall("pub-date"):
        y = pd_el.findtext("year")
        if y and y.strip().isdigit():
            year = int(y.strip())
            break

    paper = PaperMeta(
        paper_id=f"doi:{doi.lower()}" if doi else path.stem,
        title=_jats_text(meta.find("title-group/article-title")) or path.stem,
        authors=_format_authors(names),
        year=year,
        journal=_jats_text(root.find(".//journal-meta//journal-title")),
        doi=doi,
        url=f"https://doi.org/{doi}" if doi else f"https://europepmc.org/article/PMC/{pmcid}",
    )

    sections: list[Document] = []
    abstract = " ".join(_jats_text(a) for a in meta.findall("abstract") if a.get("abstract-type") is None)
    if abstract:
        sections.append(Document(page_content=abstract, metadata={"section": "Abstract"}))

    def walk(sec: ET.Element, trail: list[str]) -> None:
        title = _jats_text(sec.find("title"))
        if title and _SKIP_SECTIONS.match(title):
            return
        path_names = trail + ([title] if title else [])
        text = "\n\n".join(_jats_section_blocks(sec))
        if text:
            sections.append(Document(
                page_content=text,
                metadata={"section": " > ".join(path_names) or "Body"},
            ))
        for sub in sec.findall("sec"):
            walk(sub, path_names)

    body = root.find("body")
    if body is not None:
        loose = "\n\n".join(_jats_section_blocks(body))
        if loose:
            sections.append(Document(page_content=loose, metadata={"section": "Body"}))
        for sec in body.findall("sec"):
            walk(sec, [])
    return LoadedFile(paper=paper, sections=sections)


# --------------------------------------------------------------------------- PDF
def _pdf_paper_meta(path: Path, reader, first_pages: str) -> PaperMeta:
    info = reader.metadata or {}
    title = _clean_ws(str(info.get("/Title") or ""))
    if len(title) < 12 or re.match(r"(microsoft word|untitled|\S+\.(docx?|pdf))", title, re.I):
        lines = [l.strip() for l in first_pages.splitlines() if 20 <= len(l.strip()) <= 250]
        title = lines[0] if lines else path.stem
    doi_match = _DOI_RE.search(first_pages)
    doi = doi_match.group(1).rstrip(".,;)") if doi_match else ""
    year_match = re.search(r"(?:published|accepted|received|©)\D{0,40}((?:19|20)\d{2})", first_pages, re.I)
    author = _clean_ws(str(info.get("/Author") or ""))
    return PaperMeta(
        paper_id=f"doi:{doi.lower()}" if doi else path.stem,
        title=title,
        authors=author,
        year=int(year_match.group(1)) if year_match else None,
        doi=doi,
        url=f"https://doi.org/{doi}" if doi else "",
    )


def load_pdf(path: Path) -> LoadedFile:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    paper = _pdf_paper_meta(path, reader, "\n".join(t for _, t in pages[:2]))
    sections = []
    for page_no, text in pages:
        if re.match(r"^\s*references\s*$", text.strip().split("\n")[0] if text.strip() else "", re.I):
            break
        if text.strip():
            sections.append(Document(page_content=text, metadata={"page": page_no, "section": f"Page {page_no}"}))
    return LoadedFile(paper=paper, sections=sections)


# --------------------------------------------------------------------------- Office / text
def load_pptx(path: Path) -> LoadedFile:
    from pptx import Presentation

    prs = Presentation(str(path))
    sections = []
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                texts.append(shape.text_frame.text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    texts.append(" | ".join(cell.text for cell in row.cells))
        slide_text = "\n".join(t for t in texts if t.strip())
        if slide_text.strip():
            sections.append(Document(page_content=slide_text, metadata={"slide": i + 1, "section": f"Slide {i + 1}"}))
    title = _clean_ws(prs.core_properties.title or "") or path.stem
    return LoadedFile(paper=PaperMeta(paper_id=path.stem, title=title), sections=sections)


def load_docx(path: Path) -> LoadedFile:
    import docx

    d = docx.Document(str(path))
    paragraphs = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            paragraphs.append(" | ".join(cell.text for cell in row.cells))
    full_text = "\n".join(paragraphs)
    title = _clean_ws(d.core_properties.title or "") or (paragraphs[0][:200] if paragraphs else path.stem)
    doi_match = _DOI_RE.search(full_text[:5000])
    doi = doi_match.group(1).rstrip(".,;)") if doi_match else ""
    paper = PaperMeta(
        paper_id=f"doi:{doi.lower()}" if doi else path.stem,
        title=title, authors=_clean_ws(d.core_properties.author or ""), doi=doi,
        url=f"https://doi.org/{doi}" if doi else "",
    )
    sections = [Document(page_content=full_text, metadata={"section": "Document"})] if full_text.strip() else []
    return LoadedFile(paper=paper, sections=sections)


def load_text(path: Path) -> LoadedFile:
    text = path.read_text(encoding="utf-8", errors="replace")
    first = next((l.strip("# ").strip() for l in text.splitlines() if l.strip()), path.stem)
    return LoadedFile(
        paper=PaperMeta(paper_id=path.stem, title=first[:200]),
        sections=[Document(page_content=text, metadata={"section": "Document"})] if text.strip() else [],
    )


LOADERS = {
    ".pdf": load_pdf, ".pptx": load_pptx, ".docx": load_docx,
    ".xml": load_jats, ".txt": load_text, ".md": load_text,
}


def load_file(path: Path) -> LoadedFile:
    ext = path.suffix.lower()
    if ext not in LOADERS:
        raise ValueError(f"Unsupported file type: {ext}")
    return LOADERS[ext](path)


def chunk_file(path: Path, loaded: LoadedFile, file_hash: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    base_meta = {
        **loaded.paper.as_metadata(),
        "source": path.name,
        "type": path.suffix.lower().lstrip("."),
        "file_hash": file_hash,
    }
    chunks = splitter.split_documents(loaded.sections)
    out = []
    for j, c in enumerate(chunks):
        meta = {**base_meta, **c.metadata, "chunk_id": f"{path.name}::{j}"}
        # Prefix the paper title so retrieval (BM25 and dense) can match on it.
        content = f"{loaded.paper.title}\n[{meta.get('section', '')}]\n{c.page_content}"
        out.append(Document(page_content=content, metadata=meta))
    return out


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def ingest_path(path: str, single_file: str | None = None, rebuild_graph: bool = True, force: bool = False) -> int:
    from vectorstore.chroma_store import get_document_collection

    root = Path(path)
    if single_file:
        files = [root / single_file]
    elif root.is_file():
        files = [root]
    else:
        files = sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)

    if not files:
        logger.warning("No supported documents found under %s", path)
        return 0

    collection = get_document_collection()
    from llm.llm_factory import get_embeddings

    embeddings = get_embeddings()
    total_chunks = 0
    changed = False
    for f in files:
        try:
            fhash = _file_hash(f)
            existing = collection.get(where={"source": f.name}, include=["metadatas"], limit=1)
            if not force and existing["ids"] and existing["metadatas"][0].get("file_hash") == fhash:
                logger.info("Unchanged, skipping: %s", f.name)
                continue

            loaded = load_file(f)
            if not loaded.sections:
                logger.warning("No extractable text in %s, skipping.", f.name)
                continue
            chunks = chunk_file(f, loaded, fhash)

            collection.delete(where={"source": f.name})  # replace old version of this file
            vectors = embeddings.embed_documents([c.page_content for c in chunks])
            batch = 1000
            for i in range(0, len(chunks), batch):
                part = chunks[i:i + batch]
                collection.add(
                    ids=[c.metadata["chunk_id"] for c in part],
                    documents=[c.page_content for c in part],
                    metadatas=[c.metadata for c in part],
                    embeddings=vectors[i:i + batch],
                )
            total_chunks += len(chunks)
            changed = True
            logger.info("Ingested %s -> %d chunks (%s)", f.name, len(chunks), loaded.paper.title[:80])
        except Exception as e:  # noqa: BLE001
            logger.error("Failed to ingest %s: %s", f, e)

    if changed:
        if rebuild_graph and settings.kg_enabled:
            from knowledge_graph.builder import build_graph_from_collection

            build_graph_from_collection()
        bump_data_version()
    logger.info("Ingestion complete. Total chunks added: %d", total_chunks)
    return total_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB")
    parser.add_argument("--path", default=settings.documents_dir, help="Directory or file to ingest")
    parser.add_argument("--file", default=None, help="Optional single filename within --path directory")
    parser.add_argument("--no-graph", action="store_true", help="Skip rebuilding the knowledge graph")
    parser.add_argument("--force", action="store_true", help="Re-ingest files even if unchanged (after pipeline changes)")
    args = parser.parse_args()
    ingest_path(args.path, args.file, rebuild_graph=not args.no_graph, force=args.force)


if __name__ == "__main__":
    main()
