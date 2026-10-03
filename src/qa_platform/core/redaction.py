"""Makes any object safe to store: JSON-compatible, secrets masked, size-limited."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

SENSITIVE_KEYS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
)
_PATTERNS = [
    (re.compile(r"(?i)bearer\s+[a-z0-9._\-]+"), "Bearer ***"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), "sk-***"),
    (re.compile(r"(?i)\b(api[_-]?key|password|token)\s*[=:]\s*[^\s,;\"']+"), r"\1=***"),
]
MAX_DEPTH = 8
MAX_ITEMS = 50


def _is_sensitive(key: object) -> bool:
    k = str(key).lower()
    return any(s in k for s in SENSITIVE_KEYS)


def _clean_text(text: str, max_chars: int) -> str:
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    if len(text) > max_chars:
        return f"{text[:max_chars]}...[truncated {len(text) - max_chars} chars]"
    return text


def sanitize(obj: Any, max_chars: int = 4000, _depth: int = 0) -> Any:
    if _depth > MAX_DEPTH:
        return "<max depth>"
    if obj is None or isinstance(obj, bool | int | float):
        return obj
    if isinstance(obj, str):
        return _clean_text(obj, max_chars)
    if isinstance(obj, Mapping):
        return {
            str(k): "***" if _is_sensitive(k) else sanitize(v, max_chars, _depth + 1)
            for k, v in list(obj.items())[:MAX_ITEMS]
        }
    if isinstance(obj, list | tuple | set | frozenset):
        return [sanitize(v, max_chars, _depth + 1) for v in list(obj)[:MAX_ITEMS]]
    if hasattr(obj, "model_dump"):  # pydantic models
        return sanitize(obj.model_dump(), max_chars, _depth + 1)
    if hasattr(obj, "content") and hasattr(obj, "type"):  # LangChain messages
        return {"type": obj.type, "content": sanitize(obj.content, max_chars, _depth + 1)}
    return _clean_text(str(obj), max_chars)
