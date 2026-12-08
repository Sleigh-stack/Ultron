"""Local model conversation."""

from __future__ import annotations

from .brain import UltronBrain
from .thinking import ThinkingFilter, strip_thinking

__all__ = ["UltronBrain", "ThinkingFilter", "strip_thinking"]
