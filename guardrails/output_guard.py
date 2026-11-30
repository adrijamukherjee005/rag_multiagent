"""
Guardrail layer 2: checks every answer BEFORE it is shown or cached.

  - Citation integrity: every [n] / [En] marker must point to an excerpt or evidence
    sentence that was actually given to the model; invented markers are removed.
  - Grounding: each substantive sentence must be supported by the retrieved context
    (content-word overlap). The share of supported sentences is the grounding score;
    below GROUNDING_THRESHOLD the answer is flagged, and (with GUARDRAIL_LLM_CHECK) a
    model judge double-checks it.
  - Numeric fidelity (tables / inline data): numbers in the answer must appear in the
    result rows (with rounding tolerance).
  - Safety scrub: PII masking, system-prompt leakage removal, and a research-use note on
    health or medical claims.

The verdict ("pass" or "warn") and every check are returned to the UI; flagged answers
are not written to the semantic cache.
"""
from __future__ import annotations

import logging
import re

from config.settings import settings
from guardrails.input_guard import _EMAIL
from llm.structured import invoke_json

logger = logging.getLogger(__name__)

_STOP = set("""a an the and or of to in on for with by from as at is are was were be been being this that these
those it its their there which who whom whose what when where why how than then also can could may might
should would will shall not no yes into over under between among such both each other more most less least
very much many some any all only same so do does did done has have had using used use based shows show
showed study studies paper papers report reported reports result results""".split())
_CITE = re.compile(r"\[(E?)(\d+)\]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[*-])|\n+")
_NUM = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?(?![\w])")
_HEALTH = re.compile(r"\b(cure[sd]?|treat(s|ment of)?|prevent(s|ion of)?|reduc\w+ (the )?risk of|disease|diabet\w+|"
                     r"cancer|cardiovascular|kidney|patients?|dosage|supplement\w*)\b", re.I)

_BOGUS_TAG = re.compile(r"\s?\[(?:agent findings?|findings?|none|n/?a|source|sources|citation needed|data|"
                        r"knowledge graph|research papers|data tables)\]", re.I)

HEALTH_NOTE = "Note: this summarises research findings and is not medical or dietary advice."

JUDGE_PROMPT = """You check whether an answer is supported by its sources.
Reply with JSON only: {"supported": true|false, "unsupported_claims": ["<claim>", ...]}"""


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower()) if w not in _STOP and len(w) > 2}


def check_citations(answer: str, n_excerpts: int, n_evidence: int) -> tuple[str, list[str]]:
    invalid: list[str] = []

    def fix(m: re.Match) -> str:
        is_ev, num = m.group(1) == "E", int(m.group(2))
        limit = n_evidence if is_ev else n_excerpts
        if 1 <= num <= limit:
            return m.group(0)
        invalid.append(m.group(0))
        return ""

    cleaned = _CITE.sub(fix, answer)
    return re.sub(r"[ \t]+([.,;])", r"\1", cleaned), invalid


def grounding_score(answer: str, contexts: list[str]) -> tuple[float | None, list[str]]:
    """Share of substantive answer sentences whose content words are mostly found in one context."""
    ctx_words = [_content_words(c) for c in contexts if c]
    if not ctx_words:
        return None, []
    pool = set().union(*ctx_words)
    sentences = [s.strip(" -*") for s in _SENT.split(_CITE.sub("", answer)) if len(_content_words(s)) >= 4]
    if not sentences:
        return None, []
    unsupported = []
    for s in sentences:
        words = _content_words(s)
        best = max(len(words & cw) / len(words) for cw in ctx_words)
        overall = len(words & pool) / len(words)
        if max(best, overall * 0.9) < 0.5:
            unsupported.append(s)
    return round(1 - len(unsupported) / len(sentences), 3), unsupported


def check_numbers(answer: str, rows: list[dict]) -> list[str]:
    values: list[float] = []
    for r in rows:
        for v in r.values():
            try:
                values.append(float(v))
            except (TypeError, ValueError):
                for m in _NUM.findall(str(v)):
                    values.append(float(m.replace(",", "")))
    values.append(float(len(rows)))
    bad = []
    for m in _NUM.findall(answer):
        try:
            x = float(m.replace(",", ""))
        except ValueError:
            continue
        if 1900 <= x <= 2100 or (x.is_integer() and 0 <= x <= 10):
            continue  # years and small counts/ordinals
        if not any(abs(x - v) <= max(0.051 * abs(v), 0.051) for v in values):
            bad.append(m)
    return bad


def _scrub(answer: str) -> tuple[str, bool]:
    from agents.rag_agent import RAG_SYSTEM_PROMPT

    leaked = False
    for line in RAG_SYSTEM_PROMPT.splitlines():
        if len(line) > 40 and line.strip() in answer:
            answer = answer.replace(line.strip(), "")
            leaked = True
    masked = _EMAIL.sub("[EMAIL]", answer)
    return masked, leaked or masked != answer


def check_output(result: dict) -> dict:
    """Mutates result['answer'] when needed; returns the guardrail report."""
    if not settings.guardrails_enabled or result.get("error"):
        return {"verdict": "skipped", "checks": []}

    answer = str(result.get("answer", ""))
    checks: list[dict] = []
    warnings: list[str] = []
    contexts: list[str] = result.get("contexts") or []

    n_excerpts = len(result.get("sources") or [])
    n_evidence = len(result.get("evidence") or [])
    answer, invalid = check_citations(answer, n_excerpts, n_evidence)
    # Pseudo-citations small models invent, and duplicated markers ("[1] [1]").
    bogus = _BOGUS_TAG.findall(answer)
    answer = _BOGUS_TAG.sub("", answer)
    answer = re.sub(r"(\[E?\d+\])(\s*\1)+", r"\1", answer)
    invalid += bogus
    checks.append({"check": "citations", "passed": not invalid, "removed": invalid})
    if invalid:
        warnings.append(f"Removed {len(invalid)} citation(s) that did not match any source.")

    sectors = set(result.get("sectors") or [result.get("sector")])
    if sectors & {"rag", "graph"} and contexts:
        score, unsupported = grounding_score(answer, contexts)
        passed = score is None or score >= settings.grounding_threshold
        check = {"check": "grounding", "score": score, "passed": passed, "unsupported": unsupported[:5]}
        if not passed and settings.guardrail_llm_check:
            try:
                verdict = invoke_json(JUDGE_PROMPT, "SOURCES:\n" + "\n---\n".join(c[:1500] for c in contexts[:8])
                                      + f"\n\nANSWER:\n{answer}")
                check["judge_supported"] = bool(verdict.get("supported"))
                passed = check["passed"] = check["judge_supported"]
            except Exception as e:  # noqa: BLE001
                logger.warning("Grounding judge failed: %s", e)
        checks.append(check)
        if not passed:
            warnings.append("Parts of this answer may not be supported by the retrieved papers; check the sources.")
        has_cites = bool(_CITE.search(answer))
        checks.append({"check": "has_citations", "passed": has_cites})
        if not has_cites and "couldn't find" not in answer.lower() and "do not contain" not in answer.lower():
            warnings.append("The answer does not cite its sources.")

    # Viz summaries are computed from the parsed data, so only SQL summaries need this check.
    if "sql" in sectors and result.get("table_preview"):
        bad = check_numbers(answer, result["table_preview"])
        checks.append({"check": "numbers_match_data", "passed": not bad, "unmatched": bad[:10]})
        if bad:
            warnings.append(f"Some numbers ({', '.join(bad[:5])}) do not appear in the query result.")

    answer, scrubbed = _scrub(answer)
    checks.append({"check": "safety_scrub", "passed": True, "modified": scrubbed})

    if _HEALTH.search(answer) and HEALTH_NOTE not in answer:
        answer = f"{answer}\n\n_{HEALTH_NOTE}_"
        checks.append({"check": "health_disclaimer", "passed": True, "added": True})

    result["answer"] = answer.strip()
    return {"verdict": "warn" if warnings else "pass", "warnings": warnings, "checks": checks}
