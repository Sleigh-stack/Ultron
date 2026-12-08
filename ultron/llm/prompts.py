"""Prompt material kept separate from transport code."""

from __future__ import annotations

from ..config import DEFAULT_SYSTEM_PROMPT

__all__ = ["SYSTEM_PROMPT", "TOOL_CONTEXT_TEMPLATE", "FALLBACK_REPLY"]

SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT

TOOL_CONTEXT_TEMPLATE = (
    "Real-time tool data for this turn (ground truth - prioritize this over your "
    "own knowledge, and do not claim you lack real-time access): {context}"
)

FALLBACK_REPLY = "I'm having trouble reaching my reasoning engine right now."
