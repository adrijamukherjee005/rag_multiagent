"""
Helpers for getting JSON out of chat models reliably.

`extract_json()` is deliberately forgiving: models wrap JSON in markdown fences,
prepend chatter, or emit trailing text. `invoke_json()` combines provider-level JSON
mode with this parser and one corrective retry, which is what makes small local
models (3B-8B) usable for routing, SQL generation and guardrail classification.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"```(?:json|python|sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


class JSONExtractionError(ValueError):
    pass


def extract_json(text: str) -> dict[str, Any]:
    """Return the first JSON object found in `text`."""
    if text is None:
        raise JSONExtractionError("empty response")
    candidates = [text.strip()]
    candidates += [m.strip() for m in _FENCE_RE.findall(text)]

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Fall back to scanning for the first balanced {...} block.
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start():])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise JSONExtractionError(f"no JSON object in response: {text[:200]!r}")


def strip_code_fences(text: str) -> str:
    match = _FENCE_RE.search(text or "")
    return (match.group(1) if match else text or "").strip()


def invoke_json(system_prompt: str, user_content: str, temperature: float = 0.0) -> dict[str, Any]:
    """Ask the configured chat model for a JSON object; retry once with the parse error."""
    from llm.llm_factory import get_chat_llm

    llm = get_chat_llm(temperature=temperature, json_mode=True)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_content)]
    response = llm.invoke(messages)
    try:
        return extract_json(str(response.content))
    except JSONExtractionError as e:
        logger.warning("JSON parse failed (%s); retrying once with a corrective message.", e)
        messages += [
            AIMessage(content=str(response.content)),
            HumanMessage(content="That was not a valid JSON object. Reply with ONLY the JSON object."),
        ]
        response = llm.invoke(messages)
        return extract_json(str(response.content))
