from __future__ import annotations

import re

_INLINE_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
_KEY_WHITESPACE_RE = re.compile(r"\s+")


def normalize_joke_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [
        _INLINE_WHITESPACE_RE.sub(" ", line).strip()
        for line in normalized.split("\n")
    ]
    non_empty_lines = [line for line in lines if line]
    return "\n".join(non_empty_lines).strip()


def normalize_text_key(text: str) -> str:
    return _KEY_WHITESPACE_RE.sub(" ", text).strip().casefold()

