"""Small text helpers shared by agents."""
from __future__ import annotations

import re

# Bibliography markers inside paper text: [12], [3,4], [5-8], [2, 7-9], (12), superscript-free forms.
_BIB_MARKER = re.compile(r"\s?\[(?:\d{1,3}(?:\s*[,\u2013\u2014-]\s*\d{1,3})*)\]")


def strip_reference_markers(text: str) -> str:
    """Remove a paper's own citation markers so they can't be confused with the assistant's [n] citations."""
    return _BIB_MARKER.sub("", text or "")
