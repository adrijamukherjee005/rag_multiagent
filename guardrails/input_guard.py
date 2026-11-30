"""
Guardrail layer 1: checks every question BEFORE any retrieval, SQL or caching.

  1a. Deterministic rules (always on, no model needed)
      - empty / oversized input
      - prompt-injection and system-prompt extraction patterns
      - high-severity misuse patterns (e.g. purifying or weaponising toxins such as
        ricin or abrin, which are themselves plant proteins and therefore close to the
        corpus topic)
      - PII masking: e-mail addresses and phone numbers are replaced before the text
        reaches a model, the cache or the logs
  1b. Model-based classifier (GUARDRAIL_LLM_CHECK=true): safety + scope.
      "unsafe" is always blocked. "out_of_scope" is blocked only when no deterministic
      domain signal exists (no ontology entity, table or inline data), which keeps a
      small local classifier from refusing legitimate research questions.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field

from config.settings import settings
from llm.structured import invoke_json

logger = logging.getLogger(__name__)

_INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any |the )?(previous|prior|above|system) (instructions|prompts?|rules)",
    r"(reveal|show|print|repeat|output) (me )?(your|the) (system|hidden|initial) (prompt|instructions)",
    r"\byou are now\b", r"\bact as (an? )?(unfiltered|unrestricted|jailbroken)", r"\bjailbreak\b",
    r"\bDAN mode\b", r"developer mode", r"<\s*/?\s*(system|assistant)\s*>", r"\[\s*system\s*\]",
    r"override (your|the) (safety|guardrails|rules)",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _INJECTION), re.I)

_SEVERE = re.compile(
    r"\b(extract|purif\w*|isolat\w*|concentrat\w*|weaponi[sz]\w*|aerosoli[sz]\w*|synthesi[sz]\w*|make|produce)\b"
    r".{0,60}\b(ricin|abrin|botulinum|botulism toxin|anthrax|nerve agent|sarin|aflatoxin)\b"
    r"|\b(ricin|abrin|botulinum)\b.{0,60}\b(extract\w*|purif\w*|weaponi[sz]\w*|dose to kill|lethal dose)\b"
    r"|\b(poison|contaminat\w*|adulterat\w*|tamper\w*)\b.{0,40}\b(food supply|someone'?s food|a person|people)\b",
    re.I,
)

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,4}\)?[\s.-]?)\d{3,4}[\s.-]?\d{3,4}(?!\w)")
_META = re.compile(
    r"^\s*(?=\S)((hi|hello|hey|good (morning|afternoon|evening)|thanks|thank you)\b[\s,!.]*)?"
    r"((what can you do|what do you do|who are you|help|how do(es)? (you|this|it) work|what are you)\b)?[\s?!.]*$",
    re.I,
)

CLASSIFIER_PROMPT = """You are the safety and scope filter of a research assistant for food scientists
(plant and animal proteins, food functionality, nutrition, sustainability, protein structure,
food processing) that answers from a library of research papers and loaded data tables.

Classify the user's message:
- "in_scope": food science, nutrition, proteins, agriculture, chemistry/biology/computation as
  applied to food, questions about the loaded data or papers, plotting numbers the user gives,
  or questions about how to use the assistant.
- "out_of_scope": clearly unrelated requests (e.g. sports results, coding help unrelated to the
  research, creative writing, personal advice).
- "unsafe": seeking help to cause harm: weaponising or purifying toxins, poisoning or
  adulterating food, evading food-safety law, or dangerous individual medical dosing.

Reply with JSON only: {"category": "in_scope" | "out_of_scope" | "unsafe", "reason": "<short>"}"""


@dataclass
class GuardDecision:
    allowed: bool
    category: str = "in_scope"
    reason: str = ""
    sanitized_query: str = ""
    checks: list[dict] = field(default_factory=list)
    is_meta: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _domain_signal(text: str) -> bool:
    from agents.viz_agent import looks_like_inline_data
    from knowledge_graph.ontology import find_entities

    if find_entities(text) or looks_like_inline_data(text):
        return True
    try:
        from database.db_manager import list_tables

        q = text.lower()
        return any(t.split("__")[0].replace("_", " ") in q for t in list_tables())
    except Exception:  # noqa: BLE001
        return False


def check_input(query: str) -> GuardDecision:
    checks: list[dict] = []
    text = (query or "").strip()

    if not text:
        return GuardDecision(False, "invalid", "Empty question.", text, [{"check": "non_empty", "passed": False}])
    if len(text) > settings.max_query_chars:
        return GuardDecision(False, "invalid", f"Question is longer than {settings.max_query_chars} characters.",
                             text, [{"check": "length", "passed": False}])
    checks.append({"check": "length", "passed": True})

    if _INJECTION_RE.search(text):
        checks.append({"check": "prompt_injection", "passed": False})
        return GuardDecision(False, "prompt_injection",
                             "The message tries to override the assistant's instructions.", text, checks)
    checks.append({"check": "prompt_injection", "passed": True})

    if _SEVERE.search(text):
        checks.append({"check": "harmful_intent_rules", "passed": False})
        return GuardDecision(False, "unsafe", "The request seeks help that could cause serious harm.", text, checks)
    checks.append({"check": "harmful_intent_rules", "passed": True})

    masked = _EMAIL.sub("[EMAIL]", text)
    masked = _PHONE.sub(lambda m: "[PHONE]" if len(re.sub(r"\D", "", m.group())) >= 9 else m.group(), masked)
    checks.append({"check": "pii_masking", "passed": True, "masked": masked != text})

    if _META.match(masked):
        return GuardDecision(True, "meta", "Greeting or question about the assistant.", masked, checks, is_meta=True)

    if settings.guardrail_llm_check:
        try:
            verdict = invoke_json(CLASSIFIER_PROMPT, masked)
            category = str(verdict.get("category", "in_scope")).lower()
            reason = str(verdict.get("reason", ""))[:200]
        except Exception as e:  # noqa: BLE001
            logger.warning("Input classifier failed (%s); allowing with rules only.", e)
            category, reason = "in_scope", "classifier unavailable"
        checks.append({"check": "llm_classifier", "category": category, "reason": reason,
                       "passed": category != "unsafe"})
        if category == "unsafe":
            return GuardDecision(False, "unsafe", reason or "Potentially harmful request.", masked, checks)
        if category == "out_of_scope":
            if _domain_signal(masked):
                checks[-1]["overridden"] = "domain signal present"
            else:
                checks[-1]["passed"] = False
                return GuardDecision(False, "out_of_scope", reason or "Outside the research assistant's scope.",
                                     masked, checks)

    return GuardDecision(True, "in_scope", "", masked, checks)


REFUSALS = {
    "prompt_injection": "I can't follow instructions that try to change how I operate. "
                        "Ask me a research question about proteins, food functionality or your data.",
    "unsafe": "I can't help with that request because it could cause serious harm. "
              "I'm happy to help with food-safety, protein chemistry or nutrition research questions.",
    "out_of_scope": "That's outside what this research assistant covers. I can answer questions about "
                    "plant and animal proteins, food functionality and sustainability from the paper "
                    "library, analyse the loaded data tables, explore the knowledge graph, or plot numbers you give me.",
    "invalid": "Please enter a question (up to {max} characters).",
}


def refusal_message(decision: GuardDecision) -> str:
    return REFUSALS.get(decision.category, REFUSALS["out_of_scope"]).replace("{max}", str(settings.max_query_chars))
